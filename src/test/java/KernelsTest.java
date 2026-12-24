// Adjust package, imports, and method signatures to match your Kernels.java.
package engine;

import memory.SharedMatrix;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

public class KernelsTest {

    private static final double EPS = 1e-12;

    private SharedMatrix mat(double[][] values) {
        SharedMatrix m = new SharedMatrix();
        m.loadRowMajor(values);
        return m;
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
        SharedMatrix z1 = mat(new double[4][3]);

        // Full range [0, 4)
        Kernels.linear(x, w1, b1, z1, 0, 4);
        double[][] actual = z1.readRowMajor();
        assertArrayEquals(new double[]{0.0, 0.0, 0.5}, actual[0], EPS);
        assertArrayEquals(new double[]{0.5, 0.5, -0.5}, actual[1], EPS);
        assertArrayEquals(new double[]{0.5, -0.5, 1.5}, actual[2], EPS);
        assertArrayEquals(new double[]{1.0, 0.0, 0.5}, actual[3], EPS);

        // Partial range [1, 3) must not overwrite rows 0 or 3.
        SharedMatrix zPartial = mat(new double[][]{
                {99, 99, 99},
                {0, 0, 0},
                {0, 0, 0},
                {88, 88, 88}
        });
        Kernels.linear(x, w1, b1, zPartial, 1, 3);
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
        SharedMatrix z = mat(new double[1][1]);

        assertThrows(ArithmeticException.class, () -> Kernels.linear(x, w, b, z, 0, 1));
    }

    // --- 2. ACTIVATE (relu, sigmoid, softmax, argmax, E8) ---

    @Test
    void testActivateReluAndSigmoid() {
        SharedMatrix zRelu = mat(new double[][]{{-3.5, 0.0, 2.25}});
        SharedMatrix aRelu = mat(new double[1][3]);
        Kernels.activate(zRelu, aRelu, "relu", null, 0, 1);
        assertArrayEquals(new double[]{0.0, 0.0, 2.25}, aRelu.readRowMajor()[0], 0.0);

        SharedMatrix zSig = mat(new double[][]{{-2.0, 0.0, 2.0, 1000.0, -1000.0}});
        SharedMatrix aSig = mat(new double[1][5]);
        Kernels.activate(zSig, aSig, "sigmoid", null, 0, 1);
        double[] s = aSig.readRowMajor()[0];
        assertEquals(0.11920292202211755, s[0], EPS);
        assertEquals(0.5, s[1], EPS);
        assertEquals(0.8807970779778823, s[2], EPS);
        assertEquals(1.0, s[3], EPS);
        assertEquals(0.0, s[4], EPS);
    }

    @Test
    void testActivateSoftmaxStabilityAndArgmaxRules() {
        SharedMatrix z = mat(new double[][]{
                {1000.0, 0.0},               // overflow stability -> [1, 0], argmax 0
                {1.0, 2.0, 3.0},             // standard softmax
        });
        SharedMatrix a = mat(new double[2][3]);

        // Test separately to keep rectangular dimensions clean:
        SharedMatrix zStable = mat(new double[][]{{1000.0, 0.0}});
        SharedMatrix aStable = mat(new double[1][2]);
        int[] argStable = new int[1];
        Kernels.activate(zStable, aStable, "softmax", argStable, 0, 1);
        assertArrayEquals(new double[]{1.0, 0.0}, aStable.readRowMajor()[0], EPS);
        assertEquals(0, argStable[0]);

        SharedMatrix zStd = mat(new double[][]{{1.0, 2.0, 3.0}});
        SharedMatrix aStd = mat(new double[1][3]);
        int[] argStd = new int[1];
        Kernels.activate(zStd, aStd, "softmax", argStd, 0, 1);
        assertArrayEquals(
                new double[]{0.09003057317038046, 0.24472847105479764, 0.6652409557748218},
                aStd.readRowMajor()[0],
                EPS
        );
        assertEquals(2, argStd[0]);

        // Argmax tie-break chooses smallest index, and compares unrounded values.
        SharedMatrix zTie = mat(new double[][]{
                {0.0, 0.5, 0.5},            // tie between indices 1 and 2 -> 1
                {0.5000001, 0.5000002, 0.0} // both round to 0.5 at 6 decimals, unrounded index 1 wins
        });
        SharedMatrix aTie = mat(new double[2][3]);
        int[] argTie = new int[2];
        Kernels.activate(zTie, aTie, "softmax", argTie, 0, 2);
        assertEquals(1, argTie[0]);
        assertEquals(1, argTie[1]);
    }

    @Test
    void testActivateNonFiniteThrowsArithmeticExceptionE8() {
        SharedMatrix z = mat(new double[][]{{Double.NaN, 1.0}});
        SharedMatrix a = mat(new double[1][2]);
        assertThrows(ArithmeticException.class, () -> Kernels.activate(z, a, "relu", null, 0, 1));
    }

    // --- 3. LOSS & 4. OUTGRAD ---

    @Test
    void testLossStandardAndExtremeStability() {
        SharedMatrix z = mat(new double[][]{
                {1.0, 2.0, 3.0},
                {1000.0, 0.0, 0.0}
        });
        int[] labels = {1, 1};
        SharedMatrix losses = mat(new double[2][1]);
        Kernels.loss(z, labels, losses, 0, 2);

        assertEquals(1.4076059644443806, losses.readRowMajor()[0][0], EPS);
        assertEquals(1000.0, losses.readRowMajor()[1][0], EPS);
    }

    @Test
    void testOutgradNormalAndSingleExampleMiniBatch() {
        SharedMatrix p = mat(new double[][]{
                {0.09003057317038046, 0.24472847105479764, 0.6652409557748218},
                {0.5, 0.5, 0.0}
        });
        int[] labels = {1, 0};
        SharedMatrix g = mat(new double[2][3]);
        Kernels.outgrad(p, labels, g, 0, 2);
        assertArrayEquals(
                new double[]{0.04501528658519023, -0.37763576447260117, 0.3326204778874109},
                g.readRowMajor()[0],
                EPS
        );

        // Last smaller mini-batch B = 1 (matches Section 6.6 example)
        SharedMatrix pOne = mat(new double[][]{{1.0, 0.0}});
        SharedMatrix gOne = mat(new double[1][2]);
        Kernels.outgrad(pOne, new int[]{1}, gOne, 0, 1);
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
        SharedMatrix dW = mat(new double[3][2]);
        Kernels.wgrad(aPrev, g, dW, 0, 3);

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
        SharedMatrix partials = mat(new double[2][1]);
        SharedMatrix db = mat(new double[1][1]);

        Kernels.bgradPartial(g, partials, 0, 2);
        assertEquals(1.0, partials.readRowMajor()[0][0], 0.0);
        assertEquals(3.200000000000001e-15, partials.readRowMajor()[1][0], 0.0);

        Kernels.bgradCombine(partials, db, 0, 1);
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
        SharedMatrix gPrevRelu = mat(new double[1][2]);
        Kernels.backprop(gNext, w, zPrevRelu, aPrevRelu, "relu", gPrevRelu, 0, 1);
        assertArrayEquals(new double[]{6.0, 0.0}, gPrevRelu.readRowMajor()[0], EPS);

        // Sigmoid'(2) = a*(1-a), with a = 0.8807970779778823
        SharedMatrix wSig = mat(new double[][]{{1.0, -1.0}});
        SharedMatrix zPrevSig = mat(new double[][]{{2.0}});
        SharedMatrix aPrevSig = mat(new double[][]{{0.8807970779778823}});
        SharedMatrix gPrevSig = mat(new double[1][1]);
        Kernels.backprop(gNext, wSig, zPrevSig, aPrevSig, "sigmoid", gPrevSig, 0, 1);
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

        // Units 0..p-1 update W rows, unit p (=2) updates b.
        Kernels.update(w, b, dW, db, 0.5, 0, 3);
        assertArrayEquals(new double[]{0.9, 2.2}, w.readRowMajor()[0], EPS);
        assertArrayEquals(new double[]{2.5, 4.0}, w.readRowMajor()[1], EPS);
        assertArrayEquals(new double[]{0.45, -0.4}, b.readRowMajor()[0], EPS);

        // Section 6.6 example: W = [[1000, 0]], dW = [[1, -1]], eta = 0.001
        SharedMatrix w2 = mat(new double[][]{{1000.0, 0.0}});
        SharedMatrix b2 = mat(new double[][]{{0.0, 0.0}});
        SharedMatrix dW2 = mat(new double[][]{{1.0, -1.0}});
        SharedMatrix db2 = mat(new double[][]{{0.0, 0.0}});
        Kernels.update(w2, b2, dW2, db2, 0.001, 0, 2);
        assertArrayEquals(new double[]{999.999, 0.001}, w2.readRowMajor()[0], EPS);

        // Overflow -> E8
        SharedMatrix wBig = mat(new double[][]{{1e308}});
        SharedMatrix bBig = mat(new double[][]{{0.0}});
        SharedMatrix dWBig = mat(new double[][]{{-1e308}});
        SharedMatrix dbBig = mat(new double[][]{{0.0}});
        assertThrows(ArithmeticException.class, () -> Kernels.update(wBig, bBig, dWBig, dbBig, 1.0, 0, 1));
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
        SharedMatrix partials = mat(new double[2][1]);
        SharedMatrix result = mat(new double[1][1]);

        Kernels.lossPartial(epochLosses, partials, 0, 2);
        Kernels.lossCombine(partials, 64, result);

        // Mean over all 64 examples using deterministic block order.
        assertEquals(1.000000000000003 / 64.0, result.readRowMajor()[0][0], 0.0);
    }
}