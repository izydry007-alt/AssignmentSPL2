package spl.synapse;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import memory.SharedMatrix;
import parser.SynapseException;
import java.util.List;
import java.util.ArrayList;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.UnitRange;

public final class Trainer {
    InputSpec spec; 
    BatchRunner runner; 
    public Trainer(InputSpec spec, BatchRunner runner) {
        this.spec = spec; 
        this.runner = runner; 

    }

    public String run() throws SynapseException, InterruptedException {
        int[] labels = spec.getLabels();
        SharedMatrix losses = new SharedMatrix(1,labels.length);
        SharedMatrix blocks = null;
        List<SharedMatrix> epochLosses = new ArrayList<SharedMatrix>(); 
        List<SharedMatrix> weights = new ArrayList<SharedMatrix>();
        List<SharedMatrix> biases = new ArrayList<SharedMatrix>();

        
        int numExamples = spec.getLabels().length;
        int batchSize = spec.getBatchSize(); 
        boolean flag = true;
        double [][] input =  spec.getInputs();

        for(int epoch = 1 ; epoch <= spec.getEpochs(); epoch++){
            int minibtchIndex = 0; 
            minibtchIndex++;
            for(int i = 0; flag; i = i + batchSize){
                runner.setPosition(epoch,minibtchIndex);
                int startBatch;
                int finishBatch;
                if(i + batchSize < numExamples){
                    startBatch = i; 
                    finishBatch = i + batchSize - 1;
                }
                else{
                    startBatch = i;
                    finishBatch = numExamples - 0; 
                    batchSize = numExamples - i; 
                    flag = false;
                }
                
                SharedMatrix[] layersA = new SharedMatrix[spec.getLayers().size() + 1];
                SharedMatrix[] layersZ = new SharedMatrix[spec.getLayers().size()]; 
                double [][] minibtch = copyRows(input,startBatch, finishBatch); 
                SharedMatrix a = new SharedMatrix(minibtch); 
                SharedMatrix z = new SharedMatrix(a.length(), spec.getLayers().get(0).getWeights()[0].length); 
                runLINEAR(spec, 0, a,z, runner, spec.getInputs().length);
                a = new SharedMatrix(z.length(), z.cols()); 
                int [] argmax = new int[layersA.length]; 
                runACTIVATOR(spec,0, a,z, runner,z.length(),argmax);
                layersA[0] = new SharedMatrix(spec.getInputs()); 
                layersA[1] = a;
                layersZ[0] = z; 

                for(int j = 1; j < spec.getLayers().size(); j++){
                    z = new SharedMatrix(a.length(), spec.getLayers().get(j).getWeights()[0].length);
                    runLINEAR(spec, j, a,z, runner, a.length()); 
                    a = new SharedMatrix(z.length(), z.cols()); 
                    runACTIVATOR(spec,j, a,z, runner,z.length(),argmax);
                    layersA[i + 1] = a;
                    layersZ[i] = z; 
                }

                SharedMatrix g = new SharedMatrix(a.length(), a.cols()); 
                UnitRange lossBody = Kernels.loss(z,labels, startBatch, losses); 
                runner.run(KernelType.LOSS,"loss",batchSize,lossBody); 

                UnitRange OGBody = Kernels.outgrad(a ,labels, startBatch,  g); 
                runner.run(KernelType.OUTGRAD,"layer["+ (spec.getLayers().size() - 1) +"]",batchSize, OGBody);
                for(int k = spec.getLayers().size() - 1; k > 0; k--){ 
                    SharedMatrix dw = new SharedMatrix(layersA[k].cols(), g.cols());
                    UnitRange WGBody = Kernels.wgrad(layersA[k] ,g, dw); 
                    runner.run(KernelType.WGRAD,"layer["+k+"]",spec.getLayers().get(k).getWeights().length, WGBody);

                    
                    blocks = new SharedMatrix((g.length() + 32 - 1) / 32, g.cols());
                    UnitRange BGBody = Kernels.bgradPartial(g, blocks);
                    runner.run(KernelType.BGRAD_PARTIAL,"layer["+k+"]",blocks.length(), BGBody);

                    SharedMatrix db = new SharedMatrix(1,blocks.cols()); 
                    UnitRange BGCBody = Kernels.bgradCombine(blocks, db);
                    runner.run(KernelType.BGRAD_COMBINE,"layer["+k+"]",db.cols(),BGCBody); 

                    SharedMatrix w = new SharedMatrix(spec.getLayers().get(k).getWeights());
                    SharedMatrix b = new SharedMatrix(spec.getLayers().get(k).getBias());
                    if(i > 1){
                        SharedMatrix gPrev = new SharedMatrix(g.length(),w.cols());
                        UnitRange BPBody = Kernels.backprop(g, w, layersZ[k - 1] , layersA[k],spec.getLayers().get(k - 1).getActivation(), gPrev);
                        runner.run(KernelType.BACKPROP,"layer["+k+"]",batchSize,BPBody); 
                    }

                    UnitRange upBody = Kernels.update(w,b, dw, db, spec.getLearningRate());
                    runner.run(KernelType.UPDATE,"layer["+k+"]",spec.getLayers().get(k).getWeights().length - 1,upBody);

                    
            
                    
                }
            }
            UnitRange LPBody = Kernels.lossPartial(losses, blocks);  
            runner.run(KernelType.LOSS_PARTIAL,"loss",(input.length + 32 - 1) / 32,LPBody);

            SharedMatrix epochLoss = new SharedMatrix(1,1);
            UnitRange LCBody = Kernels.lossCombine(blocks, batchSize, epochLoss);
            runner.run(KernelType.LOSS_COMBINE,"loss",1,LCBody );
            epochLosses.add(epochLoss);
        }
        for(LayerSpec lay: spec.getLayers()){
            weights.add(new SharedMatrix(lay.getWeights()));
            biases.add(new SharedMatrix(lay.getBias()));
        }
        return OutputWriter.training(epochLosses,weights,biases);
    }

    public static void runLINEAR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z, BatchRunner runner,int units){
        SharedMatrix w = new SharedMatrix(spec.getLayers().get(layer).getWeights()); 
        SharedMatrix b = new SharedMatrix(spec.getLayers().get(layer).getBias()); 
        UnitRange body = Kernels.linear(a,w,b,z); 
        runner.run(KernelType.LINEAR,"layer["+layer+"]",units,body); 
    }

    public static void runACTIVATOR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z, BatchRunner runner,int units, int [] argmax){
        UnitRange body = Kernels.activate(z,a,spec.getLayers().get(layer).getActivation(), argmax); 
        runner.run(KernelType.ACTIVATE,"layer["+layer+"]",units,body); 
        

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

