package spl.synapse;

import parser.InputSpec;
import parser.SynapseException;

public final class InferenceRunner {
    private InferenceRunner() {
<<<<<<< HEAD
        throw new UnsupportedOperationException("Not implemented");
    }

    public static String run(InputSpec spec, BatchRunner runner) throws SynapseException, InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
=======
        this;
    }

    public static String run(InputSpec spec, BatchRunner runner) throws SynapseException, InterruptedException {
        List<LayerSpec> layers = spec.getLayers();
        SharedMatrix a = new SharedMatrix(spec.getInputs()); 
        SharedMatrix z = new SharedMatrix(a.length(), spec.getLayers.get(0).getWeights()[0].length()); 
        runLINEAR(spec, 0, a,z, runner, spec.getInputs().length());
        Kernels ker = new Kernels();
        a = new SharedMatrix(z.length(), z.cols()); 
        int [] argmax = new int[]; 
        runACTIVATOR(spec,0, a,z, runner,z.length(),argmax);

        for(int i = 1; i < spec.getLayers().size(); i++){
            z = new SharedMatrix(a.length(), spec.getLayers.get(i).getWeights()[0].length())
            runLINEAR(spec, i, a,z, runner, a.length()); 
            a = new SharedMatrix(z.length(), z.cols()); 
            runACTIVATOR(spec,i, a,z, runner,z.length(),argmax);
        }
        
        return OutputWriter.error(a,argmax); 
    }
    
    public static void runLINEAR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z, BatchRunner runner,int units){
        SharedMatrix w = new SharedMatrix(spec.getLayers.get(layer).getWeights()); 
        SharedMatrix b = new SharedMatrix(spec.getLayers.get(layer).getBias()); 
        UnitRange body = Kernels.linear(a,w,b,z); 
        runner.run("LINEAR","layer["+layer+"]",units,body); 
    }

    public static void runACTIVATOR(InputSpec spec, int layer, SharedMatrix a, SharedMatrix z, BatchRunner runner,int units, int [] argmax){
        UnitRange body = Kernels.activate(z,a,spec.getLayers.get(layer).getActivation(), argmax); 
        runner.run("ACTIVATE","layer["+layer+"]",units,body); 
>>>>>>> origin/izhar
    }
}
