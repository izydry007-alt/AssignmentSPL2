package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
<<<<<<< HEAD
import memory.SharedVector;
=======
>>>>>>> origin/izhar

public final class Kernels {
    public static final int BLOCK = 32;

    private Kernels() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
<<<<<<< HEAD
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
        return (first, last) -> {
            int b = p.length();
            for (int i = first; i <= last; i++) {
                double[] pRow = p.get(i).toArray();
                double[] result = new double[pRow.length];
                int label = labels[offset + i];

                for (int j = 0; j < pRow.length; j++) {
                    double y = (j == label) ? 1.0 : 0.0;
                    double val = (pRow[j] - y) / b;
                    if (!Double.isFinite(val)) {
                        throw new ArithmeticException("non-finite value");
                    }
                    result[j] = val;
                }

                SharedVector gRow = g.get(i);
                gRow.writeLock();
                try {
                    for (int j = 0; j < result.length; j++) {
                        gRow.set(j, result[j]);
                    }
                } finally {
                    gRow.writeUnlock();
                }
            }
        };
    }

    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
        return (first, last) -> {
            double[][] aRows = aPrev.readRowMajor();
            double[][] gRows = g.readRowMajor();
            int batchSize = aRows.length;
            int cols = dW.cols();

            for (int r = first; r <= last; r++) {
                double[] result = new double[cols];

                for (int j = 0; j < cols; j++) {
                    double sum = 0.0;
                    for (int i = 0; i < batchSize; i++) {
                        sum += aRows[i][r] * gRows[i][j];
                    }
                    if (!Double.isFinite(sum)) {
                        throw new ArithmeticException("non-finite value");
                    }
                    result[j] = sum;
                }

                SharedVector dWRow = dW.get(r);
                dWRow.writeLock();
                try {
                    for (int j = 0; j < cols; j++) {
                        dWRow.set(j, result[j]);
                    }
                } finally {
                    dWRow.writeUnlock();
                }
            }
        };
    }

    public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
    return (first, last) -> {
        int bRows = g.length();
        int cols = blocks.cols();

        for (int b = first; b <= last; b++) {
            int rowStart = b * 32;
            int rowEnd = Math.min(bRows, rowStart + 32);

            double[][] chunk = new double[rowEnd - rowStart][];
            for (int r = rowStart; r < rowEnd; r++) {
                chunk[r - rowStart] = g.get(r).toArray();
            }

            double[] result = new double[cols];
            for (int j = 0; j < cols; j++) {
                double sum = 0.0;
                for (int r = 0; r < chunk.length; r++) {
                    sum += chunk[r][j];
                }
                if (!Double.isFinite(sum)) {
                    throw new ArithmeticException("non-finite value");
                }
                result[j] = sum;
            }

            SharedVector blockRow = blocks.get(b);
            blockRow.writeLock();
            try {
                for (int j = 0; j < cols; j++) {
                    blockRow.set(j, result[j]);
                }
            } finally {
                blockRow.writeUnlock();
            }
        }
    };
}

    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
        return (first, last) -> {
            if (first > last) {
                return;
            }
            double[][] blockRows = blocks.readRowMajor();
            int numBlocks = blockRows.length;
            double[] result = new double[last - first + 1];

            for (int j = first; j <= last; j++) {
                double sum = 0.0;
                for (int b = 0; b < numBlocks; b++) {
                    sum += blockRows[b][j];
                }
                if (!Double.isFinite(sum)) {
                    throw new ArithmeticException("non-finite value");
                }
                result[j - first] = sum;
            }

            SharedVector dbRow = db.get(0);
            dbRow.writeLock();
            try {
                for (int j = first; j <= last; j++) {
                    dbRow.set(j, result[j - first]);
                }
            } finally {
                dbRow.writeUnlock();
            }
        };
    }

    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev, SharedMatrix aPrev, Activation fPrev, SharedMatrix gPrev) {
        return (first, last) -> {
            if (first > last) {
                return;
            }
            double[][] wRows = w.readRowMajor();
            int p = wRows.length;

            for (int i = first; i <= last; i++) {
                double[] gRow = g.get(i).toArray();
                double[] zRow = zPrev.get(i).toArray();
                double[] aRow = aPrev.get(i).toArray();
                int d = gRow.length;
                double[] result = new double[p];

                for (int k = 0; k < p; k++) {
                    double sum = 0.0;
                    for (int j = 0; j < d; j++) {
                        sum += gRow[j] * wRows[k][j];
                    }
                    double val = sum * fPrev.derivative(zRow[k], aRow[k]);
                    if (!Double.isFinite(val)) {
                        throw new ArithmeticException("non-finite value");
                    }
                    result[k] = val;
                }

                SharedVector gPrevRow = gPrev.get(i);
                gPrevRow.writeLock();
                try {
                    for (int k = 0; k < p; k++) {
                        gPrevRow.set(k, result[k]);
                    }
                } finally {
                    gPrevRow.writeUnlock();
                }
            }
        };
    }

    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db, double learningRate) {
        return (first, last) -> {
            if (first > last) {
                return;
            }
            int p = w.length();

            for (int r = first; r <= last; r++) {
                SharedVector targetRow = (r < p) ? w.get(r) : b.get(0);
                SharedVector gradRow = (r < p) ? dW.get(r) : db.get(0);

                double[] cur = targetRow.toArray();
                double[] grad = gradRow.toArray();
                double[] result = new double[cur.length];

                for (int j = 0; j < cur.length; j++) {
                    double val = cur[j] - learningRate * grad[j];
                    if (!Double.isFinite(val)) {
                        throw new ArithmeticException("non-finite value");
                    }
                    result[j] = val;
                }

                targetRow.writeLock();
                try {
                    for (int j = 0; j < result.length; j++) {
                        targetRow.set(j, result[j]);
                    }
                } finally {
                    targetRow.writeUnlock();
                }
            }
        };
    }

    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
        return (first, last) -> {
            if (first > last) {
                return;
            }
            int nRows = losses.length();

            for (int b = first; b <= last; b++) {
                int rowStart = b * 32;
                int rowEnd = Math.min(nRows, rowStart + 32);

                double sum = 0.0;
                for (int r = rowStart; r < rowEnd; r++) {
                    sum += losses.get(r).toArray()[0];
                }
                if (!Double.isFinite(sum)) {
                    throw new ArithmeticException("non-finite value");
                }

                SharedVector blockRow = blocks.get(b);
                blockRow.writeLock();
                try {
                    blockRow.set(0, sum);
                } finally {
                    blockRow.writeUnlock();
                }
            }
        };
    }

    public static UnitRange lossCombine(SharedMatrix blocks, int numExamples, SharedMatrix epochLoss) {
        return (first, last) -> {
            if (first > last || first > 0 || last < 0) {
                return;
            }
            double[][] blockRows = blocks.readRowMajor();

            double sum = 0.0;
            for (int b = 0; b < blockRows.length; b++) {
                sum += blockRows[b][0];
            }

            double mean = sum / numExamples;
            if (!Double.isFinite(mean)) {
                throw new ArithmeticException("non-finite value");
            }

            SharedVector outRow = epochLoss.get(0);
            outRow.writeLock();
            try {
                outRow.set(0, mean);
            } finally {
                outRow.writeUnlock();
            }
        };
=======
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
        throw new UnsupportedOperationException("Not implemented");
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
>>>>>>> origin/izhar
    }
}
