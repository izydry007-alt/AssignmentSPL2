package parser;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import com.fasterxml.jackson.databind.JsonNode;

import spl.synapse.Activation;

public final class Validator {
    private Validator() {
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        InputParser parser = new InputParser();
        JsonNode spec = parser.parse(inputFile.toString());

        // E1: Structure check
        if (spec == null || !spec.isObject()) {
            throw SynapseException.malformed();
        }

        JsonNode modeNode = spec.get("mode");
        if (modeNode == null || !modeNode.isTextual()) {
            throw SynapseException.malformed();
        }
        String mode = modeNode.asText();
        if (!mode.equals("train") && !mode.equals("infer")) {
            throw SynapseException.malformed();
        }

        JsonNode layers = spec.get("layers");
        if (layers == null || !layers.isArray() || layers.size() == 0) {
            throw SynapseException.malformed();
        }

        for (JsonNode layer : layers) {
            if (layer == null || !layer.isObject()) {
                throw SynapseException.malformed();
            }
            if (!layer.has("weights") || !layer.has("bias")) {
                throw SynapseException.malformed();
            }
            JsonNode activationNode = layer.get("activation");
            if (activationNode == null || !activationNode.isTextual()) {
                throw SynapseException.malformed();
            }
        }

        if (!spec.has("inputs")) {
            throw SynapseException.malformed();
        }

        if (mode.equals("train")) {
            if (!spec.has("labels")
                    || !spec.has("learningRate")
                    || !spec.has("epochs")
                    || !spec.has("batchSize")) {
                throw SynapseException.malformed();
            }
        }

        // Step 1: inputs is a matrix (E6)
        JsonNode inputs = spec.get("inputs");
        if (!isMatrixValidDouble(inputs)) {
            throw SynapseException.invalidMatrix("inputs");
        }

        // Step 2: Validate each layer in order (E6 -> E6 -> E2 -> E5 -> E7 -> E7)
        int prevWidth = inputs.get(0).size();
        for (int i = 0; i < layers.size(); i++) {
            JsonNode layer = layers.get(i);
            JsonNode weights = layer.get("weights");
            JsonNode bias = layer.get("bias");
            String activation = layer.get("activation").asText();

            if (!isMatrixValidDouble(weights)) {
                throw SynapseException.invalidMatrix("layers[" + i + "].weights");
            }
            if (!isMatrixValidDouble(bias)) {
                throw SynapseException.invalidMatrix("layers[" + i + "].bias");
            }
            if (!isValidActivation(activation)) {
                throw SynapseException.unknownActivation(i, activation);
            }
            if (i < layers.size() - 1 && activation.equals("softmax")) {
                throw SynapseException.softmaxNotLast(i);
            }

            int weightRows = weights.size();
            if (weightRows != prevWidth) {
                throw SynapseException.rowsMismatch(i, prevWidth, weightRows);
            }

            int layerWidth = weights.get(0).size();
            int biasRows = bias.size();
            int biasCols = bias.get(0).size();
            if (biasRows != 1 || biasCols != layerWidth) {
                throw SynapseException.biasMismatch(i, layerWidth, biasRows, biasCols);
            }

            prevWidth = layerWidth;
        }

        // Step 3: Training mode checks (E5 -> E3 -> E4)
        if (mode.equals("train")) {
            int lastIndex = layers.size() - 1;
            String lastActivation = layers.get(lastIndex).get("activation").asText();
            if (!lastActivation.equals("softmax")) {
                throw SynapseException.trainRequiresSoftmax(lastIndex);
            }

            // E3: Hyperparameters
            JsonNode lrNode = spec.get("learningRate");
            if (lrNode == null || !lrNode.isNumber()
                    || !Double.isFinite(lrNode.asDouble())
                    || lrNode.asDouble() <= 0) {
                throw SynapseException.badHyperParameter("learningRate");
            }

            JsonNode epochsNode = spec.get("epochs");
            if (epochsNode == null || !epochsNode.isIntegralNumber()
                    || !epochsNode.canConvertToInt()
                    || epochsNode.asInt() < 1) {
                throw SynapseException.badHyperParameter("epochs");
            }

            JsonNode batchSizeNode = spec.get("batchSize");
            if (batchSizeNode == null || !batchSizeNode.isIntegralNumber()
                    || !batchSizeNode.canConvertToInt()
                    || batchSizeNode.asInt() < 1) {
                throw SynapseException.badHyperParameter("batchSize");
            }

            // E4: Labels
            JsonNode labelsNode = spec.get("labels");
            if (labelsNode == null || !labelsNode.isArray() || labelsNode.size() != inputs.size()) {
                throw SynapseException.labelsMismatch();
            }

            int outputDim = prevWidth;
            for (int i = 0; i < labelsNode.size(); i++) {
                JsonNode labelNode = labelsNode.get(i);
                if (labelNode == null || !labelNode.isIntegralNumber() || !labelNode.canConvertToInt()) {
                    throw SynapseException.badLabel(i);
                }
                int label = labelNode.asInt();
                if (label < 0 || label >= outputDim) {
                    throw SynapseException.badLabel(i);
                }
            }
        }

        List<LayerSpec> layerSpecs = parseLayers(layers);
        double[][] inputsArr = JsonNodeToDoubleArray(inputs);
        if (mode.equals("train")) {
            int[] labels = JsonNodeToIntArray(spec.get("labels"));
            double learningRate = spec.get("learningRate").asDouble();
            int epochs = spec.get("epochs").asInt();
            int batchSize = spec.get("batchSize").asInt();
            return InputSpec.forTraining(layerSpecs, inputsArr, labels, learningRate, epochs, batchSize);
        } else {
            return InputSpec.forInference(layerSpecs, inputsArr);
        }
    }

    public static boolean isMatrixValidDouble(JsonNode matrix) {
        if (matrix == null || !matrix.isArray() || matrix.size() == 0) {
            return false;
        }

        JsonNode first = matrix.get(0);
        if (first == null || !first.isArray() || first.size() == 0) {
            return false;
        }

        int cols = first.size();
        for (JsonNode row : matrix) {
            if (row == null || !row.isArray() || row.size() != cols) {
                return false;
            }
            for (JsonNode cell : row) {
                if (cell == null || !cell.isNumber() || !Double.isFinite(cell.asDouble())) {
                    return false;
                }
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
