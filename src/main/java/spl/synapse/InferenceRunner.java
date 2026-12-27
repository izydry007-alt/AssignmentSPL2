package spl.synapse;

import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.UnitRange;
import spl.synapse.kernel.KernelType;

import java.util.List;

import memory.SharedMatrix;

public final class InferenceRunner {
    private InferenceRunner() {}

    public static String run(InputSpec spec, BatchRunner runner) throws SynapseException, InterruptedException {
        List<LayerSpec> layers = spec.getLayers();
        SharedMatrix a = new SharedMatrix(spec.getInputs()); 
        SharedMatrix z = new SharedMatrix(a.length(), spec.getLayers().get(0).getWeights()[0].length); 
        runLINEAR(spec, 0, a,z, runner, spec.getInputs().length);
        a = new SharedMatrix(z.length(), z.cols()); 
        int numInputs = spec.getInputs().length;
        int[] argmax = new int[numInputs]; 
        runACTIVATOR(spec,0, a,z, runner,z.length(),argmax);

        for (int i = 1; i < layers.size(); i++) {
            int outCols = layers.get(i).getWeights()[0].length;
            z = new SharedMatrix(a.length(), outCols);
            runLINEAR(spec, i, a, z, runner, a.length());

            a = new SharedMatrix(z.length(), z.cols());
            int[] layerArgmax = (i == layers.size() - 1) ? argmax : null;
            runACTIVATOR(spec, i, a, z, runner, z.length(), layerArgmax);
        }
        
        return OutputWriter.inference(a,argmax); 
    }
    
    public static void runLINEAR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z, BatchRunner runner,int units){
        SharedMatrix w = new SharedMatrix(spec.getLayers().get(layer).getWeights()); 
        SharedMatrix b = new SharedMatrix(spec.getLayers().get(layer).getBias()); 
        UnitRange body = Kernels.linear(a,w,b,z); 
        runner.run(KernelType.LINEAR,"layers["+layer+"]",units,body); 
    }

    public static void runACTIVATOR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z, BatchRunner runner,int units, int [] argmax){
        UnitRange body = Kernels.activate(z,a,spec.getLayers().get(layer).getActivation(), argmax); 
        runner.run(KernelType.ACTIVATE,"layers["+layer+"]",units,body); 
    }
}
