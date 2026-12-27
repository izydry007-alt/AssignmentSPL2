package parser;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

import com.fasterxml.jackson.databind.JsonNode;

import spl.synapse.Activation;

import java.nio.file.Path;

public final class Validator {
    private Validator() {
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        InputParser parser = new InputParser();
        JsonNode spec = parser.parse(inputFile.toString());

        String mode = spec.get("mode").asText();
        JsonNode modeNode = spec.get("mode");
        if(isvalid(modeNode, "string", flag -> !mode.equals("train")) && !mode.equals("infer")) {
            throw SynapseException.malformed();
        }

        //E1 start
        JsonNode layers = spec.get("layers");
        JsonNode inputs = spec.get("inputs");
        if((isvalid(layers,"array", flag -> layers.size() == 0)) || (isvalid(inputs,"array", flag -> inputs.size() == 0))) {
            throw SynapseException.malformed();
        }

         
        for(JsonNode layer : layers) {
            JsonNode weights = layer.get("weights");
            JsonNode bias = layer.get("bias");
            if(isvalid(weights,"array", flag -> weights.size() == 0)) {
                throw SynapseException.malformed();
            }
            if(isvalid(bias,"array", flag -> bias.size() == 0)) {
                throw SynapseException.malformed();
            }
            if(isvalid(layer.get("activation"),"string", flag -> false)) {
                throw SynapseException.malformed();
            }
        }

        

        if(mode.equals("train")) {
            if(isvalid(spec.get("labels"),"array", labels -> labels.size() == 0)) {
                throw SynapseException.malformed();
            }
            if(isvalid(spec.get("learningRate"),"number", lr -> lr.asDouble() <= 0)) {
                throw SynapseException.malformed();
            }
            if(isvalid(spec.get("epochs"),"number", epochs -> epochs.asInt() <= 0)) {
                throw SynapseException.malformed();
            }
            if(isvalid(spec.get("batchSize"),"number", batchSize -> batchSize.asInt() <= 0)) {
                throw SynapseException.malformed();
            }
        }
        //E1 end

        //E6 start
        if (!isMatrixValid(inputs)) {
            throw SynapseException.invalidMatrix("inputs");
        }

        int index = 0;
        for (JsonNode layer : layers) {
            if (!isMatrixValid(layer.get("weights"))) {
                throw SynapseException.invalidMatrix("layers[" + index + "].weights");
            }
            index++;
        }
        
        index = 0;
        for (JsonNode layer : layers) {
            if (!isMatrixValid(layer.get("bias"))) {
                throw SynapseException.invalidMatrix("layers[" + index + "].bias");
            }
            index++;
        }

        //E6 end
        
        //E2 start
        index = 0;
        for (JsonNode layer : layers) {
            if (!isValidActivation(layer.get("activation").asText())) {
                throw SynapseException.unknownActivation(index, layer.get("activation").asText());
            }
        }

        //E2 end

        //E5 start
        for (int i = 0; i < layers.size() - 1; i++){
            if (layers.get(i).get("activation").asText().equals("softmax")) {
                throw SynapseException.softmaxNotLast(i);
            }
        }
        //E5 end


        //E7 start

        //E7.1
        if(inputs.get(0).size() != layers.get(0).get("weights").size()){
            throw SynapseException.rowsMismatch(0, inputs.get(0).size(), layers.get(0).get("weights").size());
        }
       

        for (int i = 0; i < layers.size() - 1; i++){
            if(layers.get(i).get("weights").get(0).size() != layers.get(i + 1).get("weights").size()){
                throw SynapseException.rowsMismatch(i + 1, layers.get(i).get("weights").get(0).size(), layers.get(i + 1).get("weights").size());
            }

           
        }

        //E7.2

        if(layers.get(0).get("bias").get(0).size() != layers.get(0).get("weights").get(0).size() || layers.get(0).get("bias").size() != 1){
            throw SynapseException.biasMismatch(0,layers.get(0).get("weights").get(0).size(), layers.get(0).get("bias").get(0).size(), layers.get(0).get("bias").size());
        }

        for (int i = 0; i < layers.size() - 1; i++){

            if(layers.get(i + 1).get("bias").get(0).size() != layers.get(i + 1).get("weights").get(0).size() || layers.get(i + 1).get("bias").size() != 1){
                throw SynapseException.biasMismatch(i + 1,layers.get(i + 1).get("weights").get(0).size(), layers.get(i + 1).get("bias").get(0).size(), layers.get(i + 1).get("bias").size());
            }
        }

        

        //E7 end

        //for training mode
        //E5 start
        if(layers.get(layers.size() - 1).get("activation").asText() != "softmax"){
            throw SynapseException.trainRequiresSoftmax(layers.size() - 1);
        }

        //E3 start
        if(!Double.isFinite(spec.get("learningRate").asDouble())){
            throw SynapseException.badHyperParameter("learningRate"); 
        }
        if (spec.get("epochs").asInt() < 1) {
            throw SynapseException.badHyperParameter("epochs");
        }
        if (spec.get("batchSize").asInt() < 1) {
            throw SynapseException.badHyperParameter("batchSize");
        }

        //E4 start
        if(spec.get("inputs").size() != spec.get("labels").size()){
            throw SynapseException.labelsMismatch();
        }
        
        for(int i = 0; i < spec.get("labels").size(); i++){
            if(( 0 > spec.get("labels").get(i).asInt() || spec.get("labels").get(i).asInt() >= spec.get("layers").get(i).get("bias").size())){
                throw SynapseException.badLabel(i);
            }
        }

        //E4 end
        List<LayerSpec> layerSpecs = parseLayers(spec.get("layers"));
        double[][] inputsArr = JsonNodeToDoubleArray(spec.get("inputs"));;
        if(spec.get("mode").asText().equals("train")){
            int[] labels = JsonNodeToIntArray(spec.get("labels"));
            double learningRate = spec.get("learningRate").asDouble();
            return InputSpec.forTraining(layerSpecs, inputsArr, labels, learningRate, spec.get("epochs").asInt(), spec.get("batchSize").asInt());
        } else {
            return InputSpec.forInference(layerSpecs, inputsArr);
        }
    }

    public static boolean isvalid(JsonNode o, String type, Function<JsonNode,Boolean> subValidator) {
        if (o == null || o.isNull() || !o.getNodeType().name().equals(type.toUpperCase())) {
            return true;
        }
        return subValidator.apply(o);
    }

    public static boolean isMatrixValid(JsonNode matrix) {
        if (matrix == null || matrix.size() == 0) {
            return false;
        }
        int cols = matrix.get(0).size();
        for (JsonNode row : matrix) {
            if (row.size() != cols) {
                return false;
            }
        }
        return true;
    }

    public static boolean isValidActivation(String activation) {
        return activation.equals("relu") || activation.equals("sigmoid") || activation.equals("softmax");
    }

    public static double[][] JsonNodeToDoubleArray(JsonNode matrix) {
        double[][] result = new double[matrix.size()][matrix.get(0).size()];
        for (int i = 0; i < matrix.size(); i++) {
            for (int j = 0; j < matrix.get(i).size(); j++) {
                result[i][j] = matrix.get(i).get(j).asDouble();
            }
        }
        return result;
    }

    public static int[] JsonNodeToIntArray(JsonNode array) {
        int[] result = new int[array.size()];
        for (int i = 0; i < array.size(); i++) {
            result[i] = array.get(i).asInt();
        }
        return result;
    }

    public static List<LayerSpec> parseLayers(JsonNode layers) {
        List<LayerSpec> layerSpecs = new ArrayList<>();
        for (JsonNode layer : layers) {
            double[][] weights = JsonNodeToDoubleArray(layer.get("weights"));
            double[][] bias = JsonNodeToDoubleArray(layer.get("bias"));
            String activationStr = layer.get("activation").asText();
            Activation activation = Activation.fromName(activationStr);
            layerSpecs.add(new LayerSpec(weights, bias, activation));
        }
        return layerSpecs;
    }



}
