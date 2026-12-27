package spl.synapse.kernel;

import memory.SharedMatrix;
import org.junit.jupiter.api.Test;
import spl.synapse.Activation;
import static org.junit.jupiter.api.Assertions.*;

public class KernelsTest {

    private static final double EPS = 1e-12;

    private SharedMatrix mat(double[][] values) {
        return new SharedMatrix(values);
    }

    // --- 1. LINEAR ---

    @Test
    void testLinearXorLayer0AndUnitRangeIsolation() {
        SharedMatrix x = mat(new double[][]{
                {0, 0},
                {0, 1},
                {1, 0},
                {1, 1}
        });
        SharedMatrix w1 = mat(new double[][]{
                {0.5, -0.5, 1.0},
                {0.5, 0.5, -1.0}
        });
        SharedMatrix b1 = mat(new double[][]{{0.0, 0.0, 0.5}});
        SharedMatrix z1 = new SharedMatrix(4, 3);

        // Inclusive range [0, 3]
        UnitRange range = Kernels.linear(x, w1, b1, z1);
        range.compute(0, 3);
        double[][] actual = z1.readRowMajor();
        assertArrayEquals(new double[]{0.0, 0.0, 0.5}, actual[0], EPS);
        assertArrayEquals(new double[]{0.5, 0.5, -0.5}, actual[1], EPS);
        assertArrayEquals(new double[]{0.5, -0.5, 1.5}, actual[2], EPS);
        assertArrayEquals(new double[]{1.0, 0.0, 0.5}, actual[3], EPS);

        // Inclusive partial range [1, 2] must not overwrite rows 0 or 3.
        SharedMatrix zPartial = mat(new double[][]{
                {99, 99, 99},
                {0, 0, 0},
                {0, 0, 0},
                {88, 88, 88}
        });
        Kernels.linear(x, w1, b1, zPartial).compute(1, 2);
        double[][] pActual = zPartial.readRowMajor();
        assertArrayEquals(new double[]{99, 99, 99}, pActual[0], 0.0);
        assertArrayEquals(new double[]{0.5, 0.5, -0.5}, pActual[1], EPS);
        assertArrayEquals(new double[]{0.5, -0.5, 1.5}, pActual[2], EPS);
        assertArrayEquals(new double[]{88, 88, 88}, pActual[3], 0.0);
    }

    @Test
    void testLinearOverflowThrowsArithmeticExceptionE8() {
        SharedMatrix x = mat(new double[][]{{1e308}});
        SharedMatrix w = mat(new double[][]{{10.0}});
        SharedMatrix b = mat(new double[][]{{0.0}});
        SharedMatrix z = new SharedMatrix(1, 1);

        assertThrows(ArithmeticException.class, () -> Kernels.linear(x, w, b, z).compute(0, 0));
    }

    // --- 2. ACTIVATE (relu, sigmoid, softmax, argmax, E8) ---

    @Test
    void testActivateReluAndSigmoid() {
        SharedMatrix zRelu = mat(new double[][]{{-3.5, 0.0, 2.25}});
        SharedMatrix aRelu = new SharedMatrix(1, 3);
        Kernels.activate(zRelu, aRelu, Activation.RELU, null).compute(0, 0);
        assertArrayEquals(new double[]{0.0, 0.0, 2.25}, aRelu.readRowMajor()[0], 0.0);

        SharedMatrix zSig = mat(new double[][]{{-2.0, 0.0, 2.0, 1000.0, -1000.0}});
        SharedMatrix aSig = new SharedMatrix(1, 5);
        Kernels.activate(zSig, aSig, Activation.SIGMOID, null).compute(0, 0);
        double[] s = aSig.readRowMajor()[0];
        assertEquals(0.11920292202211755, s[0], EPS);
        assertEquals(0.5, s[1], EPS);
        assertEquals(0.8807970779778823, s[2], EPS);
        assertEquals(1.0, s[3], EPS);
        assertEquals(0.0, s[4], EPS);
    }

    @Test
    void testActivateSoftmaxStabilityAndArgmaxRules() {
        SharedMatrix zStable = mat(new double[][]{{1000.0, 0.0}});
        SharedMatrix aStable = new SharedMatrix(1, 2);
        int[] argStable = new int[1];
        Kernels.activate(zStable, aStable, Activation.SOFTMAX, argStable).compute(0, 0);
        assertArrayEquals(new double[]{1.0, 0.0}, aStable.readRowMajor()[0], EPS);
        assertEquals(0, argStable[0]);

        SharedMatrix zStd = mat(new double[][]{{1.0, 2.0, 3.0}});
        SharedMatrix aStd = new SharedMatrix(1, 3);
        int[] argStd = new int[1];
        Kernels.activate(zStd, aStd, Activation.SOFTMAX, argStd).compute(0, 0);
        assertArrayEquals(
                new double[]{0.09003057317038046, 0.24472847105479764, 0.6652409557748218},
                aStd.readRowMajor()[0],
                EPS
        );
        assertEquals(2, argStd[0]);

        // Argmax tie-break chooses smallest index, and compares unrounded values.
        SharedMatrix zTie = mat(new double[][]{
                {0.0, 0.5, 0.5},            // exact tie between indices 1 and 2 -> 1
                {0.5000001, 0.5000002, 0.0} // both round to 0.383652 at 6 decimals; unrounded index 1 wins
        });
        SharedMatrix aTie = new SharedMatrix(2, 3);
        int[] argTie = new int[2];
        Kernels.activate(zTie, aTie, Activation.SOFTMAX, argTie).compute(0, 1);
        assertEquals(1, argTie[0]);
        assertEquals(1, argTie[1]);
    }

    @Test
    void testActivateNonFiniteThrowsArithmeticExceptionE8() {
        SharedMatrix z = mat(new double[][]{{Double.NaN, 1.0}});
        SharedMatrix a = new SharedMatrix(1, 2);
        assertThrows(ArithmeticException.class, () -> Kernels.activate(z, a, Activation.RELU, null).compute(0, 0));
    }

    // --- 3. LOSS & 4. OUTGRAD ---

    @Test
    void testLossStandardExtremeStabilityAndOffset() {
        SharedMatrix z = mat(new double[][]{
                {1.0, 2.0, 3.0},
                {1000.0, 0.0, 0.0}
        });
        int[] labels = {1, 1};
        SharedMatrix losses = new SharedMatrix(2, 1);
        Kernels.loss(z, labels, 0, losses).compute(0, 1);

        assertEquals(1.4076059644443806, losses.readRowMajor()[0][0], EPS);
        assertEquals(1000.0, losses.readRowMajor()[1][0], EPS);

        // Non-zero offset writes to losses[offset + i] and reads labels[offset + i].
        SharedMatrix zOffset = mat(new double[][]{{1.0, 2.0, 3.0}});
        int[] offsetLabels = {99, 1};
        SharedMatrix offsetLosses = mat(new double[][]{{77.0}, {0.0}});
        Kernels.loss(zOffset, offsetLabels, 1, offsetLosses).compute(0, 0);

        assertEquals(77.0, offsetLosses.readRowMajor()[0][0], 0.0);
        assertEquals(1.4076059644443806, offsetLosses.readRowMajor()[1][0], EPS);
    }

    @Test
    void testOutgradNormalOffsetAndSingleExampleMiniBatch() {
        SharedMatrix p = mat(new double[][]{
                {0.09003057317038046, 0.24472847105479764, 0.6652409557748218},
                {0.5, 0.5, 0.0}
        });
        int[] labels = {1, 0};
        SharedMatrix g = new SharedMatrix(2, 3);
        Kernels.outgrad(p, labels, 0, g).compute(0, 1);

        double[][] gActual = g.readRowMajor();
        assertArrayEquals(
                new double[]{0.04501528658519023, -0.37763576447260117, 0.3326204778874109},
                gActual[0],
                EPS
        );
        assertArrayEquals(new double[]{-0.25, 0.25, 0.0}, gActual[1], EPS);

        // Last smaller mini-batch B = 1 with non-zero offset (matches Section 6.6 example)
        SharedMatrix pOne = mat(new double[][]{{1.0, 0.0}});
        SharedMatrix gOne = new SharedMatrix(1, 2);
        Kernels.outgrad(pOne, new int[]{99, 1}, 1, gOne).compute(0, 0);
        assertArrayEquals(new double[]{1.0, -1.0}, gOne.readRowMajor()[0], EPS);
    }

    // --- 5. WGRAD ---

    @Test
    void testWgrad() {
        SharedMatrix aPrev = mat(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, 5.0, 6.0}
        });
        SharedMatrix g = mat(new double[][]{
                {0.5, -1.0},
                {2.0, 0.25}
        });
        SharedMatrix dW = new SharedMatrix(3, 2);
        Kernels.wgrad(aPrev, g, dW).compute(0, 2);

        double[][] actual = dW.readRowMajor();
        assertArrayEquals(new double[]{8.5, 0.0}, actual[0], EPS);
        assertArrayEquals(new double[]{11.0, -0.75}, actual[1], EPS);
        assertArrayEquals(new double[]{13.5, -1.5}, actual[2], EPS);
    }

    // --- 6. BGRAD-PARTIAL & 7. BGRAD-COMBINE (32-row determinism) ---

    @Test
    void testBgradPartialAndCombineRespects32RowBlockOrder() {
        // 64 rows: row 0 = 1.0, rows 1..63 = 1e-16.
        // Sequential sum gives 1.0, whereas 32-row blocked sum yields:
        // block 0 = 1.0, block 1 = 3.200000000000001e-15 -> 1.000000000000003.
        double[][] gArr = new double[64][1];
        gArr[0][0] = 1.0;
        for (int i = 1; i < 64; i++) {
            gArr[i][0] = 1e-16;
        }
        SharedMatrix g = mat(gArr);
        SharedMatrix partials = new SharedMatrix(2, 1);
        SharedMatrix db = new SharedMatrix(1, 1);

        Kernels.bgradPartial(g, partials).compute(0, 1);
        assertEquals(1.0, partials.readRowMajor()[0][0], 0.0);
        assertEquals(3.200000000000001e-15, partials.readRowMajor()[1][0], 0.0);

        Kernels.bgradCombine(partials, db).compute(0, 0);
        assertEquals(1.000000000000003, db.readRowMajor()[0][0], 0.0);
    }

    // --- 8. BACKPROP (relu' at 0 and sigmoid') ---

    @Test
    void testBackpropReluDerivativeAtZeroAndSigmoidDerivative() {
        SharedMatrix gNext = mat(new double[][]{{2.0, -4.0}});
        SharedMatrix w = mat(new double[][]{
                {1.0, -1.0},
                {3.0, -1.0}
        });

        // ReLU'(0) must be 0 -> col 0: (2*1 + (-4)*(-1))*1 = 6.0; col 1: (2*3 + (-4)*(-1))*0 = 0.0
        SharedMatrix zPrevRelu = mat(new double[][]{{5.0, 0.0}});
        SharedMatrix aPrevRelu = mat(new double[][]{{5.0, 0.0}});
        SharedMatrix gPrevRelu = new SharedMatrix(1, 2);
        Kernels.backprop(gNext, w, zPrevRelu, aPrevRelu, Activation.RELU, gPrevRelu).compute(0, 0);
        assertArrayEquals(new double[]{6.0, 0.0}, gPrevRelu.readRowMajor()[0], EPS);

        // Sigmoid'(2) = a*(1-a), with a = 0.8807970779778823
        SharedMatrix wSig = mat(new double[][]{{1.0, -1.0}});
        SharedMatrix zPrevSig = mat(new double[][]{{2.0}});
        SharedMatrix aPrevSig = mat(new double[][]{{0.8807970779778823}});
        SharedMatrix gPrevSig = new SharedMatrix(1, 1);
        Kernels.backprop(gNext, wSig, zPrevSig, aPrevSig, Activation.SIGMOID, gPrevSig).compute(0, 0);
        assertEquals(0.6299615124210397, gPrevSig.readRowMajor()[0][0], EPS);
    }

    // --- 9. UPDATE ---

    @Test
    void testUpdateWeightsBiasAndOverflow() {
        SharedMatrix w = mat(new double[][]{
                {1.0, 2.0},
                {3.0, 4.0}
        });
        SharedMatrix b = mat(new double[][]{{0.5, -0.5}});
        SharedMatrix dW = mat(new double[][]{
                {0.2, -0.4},
                {1.0, 0.0}
        });
        SharedMatrix db = mat(new double[][]{{0.1, -0.2}});

        // Units 0..p-1 update W rows, unit p (=2) updates b -> inclusive range [0, 2].
        Kernels.update(w, b, dW, db, 0.5).compute(0, 2);
        assertArrayEquals(new double[]{0.9, 2.2}, w.readRowMajor()[0], EPS);
        assertArrayEquals(new double[]{2.5, 4.0}, w.readRowMajor()[1], EPS);
        assertArrayEquals(new double[]{0.45, -0.4}, b.readRowMajor()[0], EPS);

        // Section 6.6 example: W = [[1000, 0]], dW = [[1, -1]], eta = 0.001
        SharedMatrix w2 = mat(new double[][]{{1000.0, 0.0}});
        SharedMatrix b2 = mat(new double[][]{{0.0, 0.0}});
        SharedMatrix dW2 = mat(new double[][]{{1.0, -1.0}});
        SharedMatrix db2 = mat(new double[][]{{0.0, 0.0}});
        Kernels.update(w2, b2, dW2, db2, 0.001).compute(0, 1);
        assertArrayEquals(new double[]{999.999, 0.001}, w2.readRowMajor()[0], EPS);

        // Overflow -> E8
        SharedMatrix wBig = mat(new double[][]{{1e308}});
        SharedMatrix bBig = mat(new double[][]{{0.0}});
        SharedMatrix dWBig = mat(new double[][]{{-1e308}});
        SharedMatrix dbBig = mat(new double[][]{{0.0}});
        assertThrows(ArithmeticException.class, () -> Kernels.update(wBig, bBig, dWBig, dbBig, 1.0).compute(0, 0));
    }

    // --- 10. LOSS-PARTIAL & 11. LOSS-COMBINE ---

    @Test
    void testLossPartialAndCombineDeterministicMean() {
        double[][] epochArr = new double[64][1];
        epochArr[0][0] = 1.0;
        for (int i = 1; i < 64; i++) {
            epochArr[i][0] = 1e-16;
        }
        SharedMatrix epochLosses = mat(epochArr);
        SharedMatrix partials = new SharedMatrix(2, 1);
        SharedMatrix result = new SharedMatrix(1, 1);

        Kernels.lossPartial(epochLosses, partials).compute(0, 1);
        Kernels.lossCombine(partials, 64, result).compute(0, 0);

        // Mean over all 64 examples using deterministic 32-row block order.
        assertEquals(1.000000000000003 / 64.0, result.readRowMajor()[0][0], 0.0);
    }
}