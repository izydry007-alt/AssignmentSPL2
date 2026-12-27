package spl.synapse;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.UnitRange;

import java.util.ArrayList;
import java.util.List;

public final class Trainer {
    private final InputSpec spec;
    private final BatchRunner runner;

    public Trainer(InputSpec spec, BatchRunner runner) {
        this.spec = spec;
        this.runner = runner;
    }

    public String run() throws SynapseException, InterruptedException {
        int[] labels = spec.getLabels();
        double[][] input = spec.getInputs();
        int numExamples = labels.length;
        int batchSize = spec.getBatchSize();
        List<LayerSpec> layers = spec.getLayers();
        int numLayers = layers.size();

        List<SharedMatrix> weights = new ArrayList<>();
        List<SharedMatrix> biases = new ArrayList<>();
        for (LayerSpec layer : layers) {
            weights.add(new SharedMatrix(layer.getWeights()));
            biases.add(new SharedMatrix(layer.getBias()));
        }

        List<SharedMatrix> epochLosses = new ArrayList<>();

        for (int epoch = 1; epoch <= spec.getEpochs(); epoch++) {
            SharedMatrix losses = new SharedMatrix(numExamples, 1);
            int minibatchIndex = 1;

            for (int startBatch = 0; startBatch < numExamples; startBatch += batchSize) {
                runner.setPosition(epoch, minibatchIndex);
                int finishBatch = Math.min(startBatch + batchSize, numExamples) - 1;
                int curBatchSize = finishBatch - startBatch + 1;

                SharedMatrix[] layersA = new SharedMatrix[numLayers + 1];
                SharedMatrix[] layersZ = new SharedMatrix[numLayers];

                SharedMatrix a = new SharedMatrix(copyRows(input, startBatch, finishBatch));
                layersA[0] = a;

                for (int l = 0; l < numLayers; l++) {
                    SharedMatrix w = weights.get(l);
                    SharedMatrix b = biases.get(l);
                    SharedMatrix z = new SharedMatrix(curBatchSize, w.cols());
                    runLINEAR(l, a, w, b, z, runner, curBatchSize);

                    a = new SharedMatrix(curBatchSize, z.cols());
                    runACTIVATOR(spec, l, a, z, runner, curBatchSize, null);

                    layersZ[l] = z;
                    layersA[l + 1] = a;
                }

                UnitRange lossBody = Kernels.loss(layersZ[numLayers - 1], labels, startBatch, losses);
                runner.run(KernelType.LOSS, "loss", curBatchSize, lossBody);

                SharedMatrix g = new SharedMatrix(curBatchSize, a.cols());
                UnitRange ogBody = Kernels.outgrad(a, labels, startBatch, g);
                runner.run(KernelType.OUTGRAD, "layers[" + (numLayers - 1) + "]", curBatchSize, ogBody);

                for (int k = numLayers - 1; k >= 0; k--) {
                    SharedMatrix w = weights.get(k);
                    SharedMatrix b = biases.get(k);

                    SharedMatrix dW = new SharedMatrix(w.length(), w.cols());
                    UnitRange wgBody = Kernels.wgrad(layersA[k], g, dW);
                    runner.run(KernelType.WGRAD, "layers[" + k + "]", dW.length(), wgBody);

                    int numBgradBlocks = (curBatchSize + Kernels.BLOCK - 1) / Kernels.BLOCK;
                    SharedMatrix bgradBlocks = new SharedMatrix(numBgradBlocks, g.cols());
                    UnitRange bgBody = Kernels.bgradPartial(g, bgradBlocks);
                    runner.run(KernelType.BGRAD_PARTIAL, "layers[" + k + "]", numBgradBlocks, bgBody);

                    SharedMatrix db = new SharedMatrix(1, g.cols());
                    UnitRange bgcBody = Kernels.bgradCombine(bgradBlocks, db);
                    runner.run(KernelType.BGRAD_COMBINE, "layers[" + k + "]", db.cols(), bgcBody);

                    SharedMatrix gPrev = null;
                    if (k > 0) {
                        gPrev = new SharedMatrix(curBatchSize, w.length());
                        UnitRange bpBody = Kernels.backprop(
                                g, w, layersZ[k - 1], layersA[k],
                                layers.get(k - 1).getActivation(), gPrev
                        );
                        runner.run(KernelType.BACKPROP, "layers[" + k + "]", curBatchSize, bpBody);
                    }

                    UnitRange upBody = Kernels.update(w, b, dW, db, spec.getLearningRate());
                    runner.run(KernelType.UPDATE, "layers[" + k + "]", w.length() + 1, upBody);

                    if (k > 0) {
                        g = gPrev;
                    }
                }

                minibatchIndex++;
            }

            runner.setPosition(epoch, 0);

            int numLossBlocks = (numExamples + Kernels.BLOCK - 1) / Kernels.BLOCK;
            SharedMatrix lossBlocks = new SharedMatrix(numLossBlocks, 1);
            UnitRange lpBody = Kernels.lossPartial(losses, lossBlocks);
            runner.run(KernelType.LOSS_PARTIAL, "loss", numLossBlocks, lpBody);

            SharedMatrix epochLoss = new SharedMatrix(1, 1);
            UnitRange lcBody = Kernels.lossCombine(lossBlocks, numExamples, epochLoss);
            runner.run(KernelType.LOSS_COMBINE, "loss", 1, lcBody);
            epochLosses.add(epochLoss);
        }

        return OutputWriter.training(epochLosses, weights, biases);
    }

    public static void runLINEAR(int layer, SharedMatrix a, SharedMatrix w, SharedMatrix b,
                                 SharedMatrix z, BatchRunner runner, int units) {
        UnitRange body = Kernels.linear(a, w, b, z);
        runner.run(KernelType.LINEAR, "layers[" + layer + "]", units, body);
    }

    public static void runACTIVATOR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z,
                                    BatchRunner runner, int units, int[] argmax) {
        UnitRange body = Kernels.activate(z, a, spec.getLayers().get(layer).getActivation(), argmax);
        runner.run(KernelType.ACTIVATE, "layers[" + layer + "]", units, body);
    }

    public static double[][] copyRows(double[][] source, int x, int y) {
        int numRows = y - x + 1;
        double[][] result = new double[numRows][];

        for (int i = 0; i < numRows; i++) {
            double[] row = source[x + i];
            result[i] = new double[row.length];
            for (int j = 0; j < row.length; j++) {
                result[i][j] = row[j];
            }
        }

        return result;
    }
}
