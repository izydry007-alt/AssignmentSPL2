package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
import memory.SharedVector;

public final class Kernels {
    public static final int BLOCK = 32;

    private Kernels() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
        return (first, last) -> {
            double[] bias = b.get(0).toArray();
            double[][] weights = w.readRowMajor();
            int wRows = weights.length;
            int cols = bias.length;

            for (int i = first; i <= last; i++) {
                double[] aRow = a.get(i).toArray();
                double[] result = new double[cols];

                for (int j = 0; j < cols; j++) {
                    double sum = 0.0;
                    for (int k = 0; k < wRows; k++) {
                        sum += aRow[k] * weights[k][j];
                    }
                    sum += bias[j];
                    result[j] = sum;
                }

                SharedVector zRow = z.get(i);
                zRow.writeLock();
                try {
                    for (int j = 0; j < cols; j++) {
                        zRow.set(j, result[j]);
                    }
                } finally {
                    zRow.writeUnlock();
                }
            }
        };
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
    return (first, last) -> {
        for (int i = first; i <= last; i++) {
            double[] zVals = z.get(i).toArray();
            double[] result = new double[zVals.length];

            if (f.isElementwise()) {
                for (int j = 0; j < zVals.length; j++) {
                    result[j] = f.apply(zVals[j]);
                }
            } else {
                Activation.softmaxRow(zVals, result);
            }

            SharedVector aRow = a.get(i);
            aRow.writeLock();
            try {
                for (int j = 0; j < result.length; j++) {
                    aRow.set(j, result[j]);
                }
            } finally {
                aRow.writeUnlock();
            }

            if (argmax != null) {
                int maxIdx = 0;
                double maxVal = result[0];
                for (int j = 1; j < result.length; j++) {
                    if (result[j] > maxVal) {
                        maxVal = result[j];
                        maxIdx = j;
                    }
                }
                argmax[i] = maxIdx;
            }
        }
    };
}

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
    return (first, last) -> {
        for (int i = first; i <= last; i++) {
            double[] zRow = z.get(i).toArray();

            double m = zRow[0];
            for (int j = 1; j < zRow.length; j++) {
                if (zRow[j] > m) {
                    m = zRow[j];
                }
            }

            double s = 0.0;
            for (int j = 0; j < zRow.length; j++) {
                s += StrictMath.exp(zRow[j] - m);
            }

            int label = labels[offset + i];
            double lossValue = (m + StrictMath.log(s)) - zRow[label];
            if (!Double.isFinite(lossValue)) {
                throw new ArithmeticException("non-finite value");
            }

            SharedVector lossRow = losses.get(offset + i);
            lossRow.writeLock();
            try {
                lossRow.set(0, lossValue);
            } finally {
                lossRow.writeUnlock();
            }
        }
    };
}

    public static UnitRange outgrad(SharedMatrix p, int[] labels, int offset, SharedMatrix g) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev, SharedMatrix aPrev,
                                     Activation fPrev, SharedMatrix gPrev) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db,
                                   double learningRate) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange lossCombine(SharedMatrix blocks, int numExamples, SharedMatrix epochLoss) {
        throw new UnsupportedOperationException("Not implemented");
    }
}
