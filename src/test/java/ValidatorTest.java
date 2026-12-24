// Adjust package and imports to match your project structure.


import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

public class ValidatorTest {

    // --- Helper methods ---

    private Path writeTempJson(String content) throws Exception {
        Path temp = Files.createTempFile("synapse-validator-", ".json");
        Files.write(temp, content.getBytes(StandardCharsets.UTF_8));
        return temp;
    }

    private void assertError(String json, String expectedCode, String expectedAt, String expectedMessage) throws Exception {
        Path file = writeTempJson(json);
        try {
            // Adapt this call to match your Validator.validate(...) signature and return/exception type.
            ValidationResult result = Validator.validate(file.toString());
            assertFalse(result.isValid(), "Expected validation error " + expectedCode + " but passed");
            assertEquals(expectedCode, result.getErrorCode());
            assertEquals(expectedAt, result.getErrorAt());
            assertEquals(expectedMessage, result.getErrorMessage());
        } finally {
            Files.deleteIfExists(file);
        }
    }

    private void assertValid(String json) throws Exception {
        Path file = writeTempJson(json);
        try {
            ValidationResult result = Validator.validate(file.toString());
            assertTrue(result.isValid(), "Expected valid input, got error: " + result.getErrorCode() + " at " + result.getErrorAt());
        } finally {
            Files.deleteIfExists(file);
        }
    }

    private static final String VALID_INFER_XOR =
            "{"
            + "\"mode\":\"infer\","
            + "\"layers\":["
            + "  {\"weights\":[[0.5,-0.5,1.0],[0.5,0.5,-1.0]],\"bias\":[[0,0,0.5]],\"activation\":\"relu\"},"
            + "  {\"weights\":[[1,-1],[-1,1],[0.5,0.5]],\"bias\":[[0,0]],\"activation\":\"softmax\"}"
            + "],"
            + "\"inputs\":[[0,0],[0,1],[1,0],[1,1]]"
            + "}";

    private static final String VALID_TRAIN_XOR =
            "{"
            + "\"mode\":\"train\","
            + "\"layers\":["
            + "  {\"weights\":[[0.5,-0.5,1.0],[0.5,0.5,-1.0]],\"bias\":[[0,0,0.5]],\"activation\":\"relu\"},"
            + "  {\"weights\":[[1,-1],[-1,1],[0.5,0.5]],\"bias\":[[0,0]],\"activation\":\"softmax\"}"
            + "],"
            + "\"inputs\":[[0,0],[0,1],[1,0],[1,1]],"
            + "\"labels\":[0,1,1,0],"
            + "\"learningRate\":0.1,"
            + "\"epochs\":3,"
            + "\"batchSize\":3"
            + "}";

    // --- Valid cases ---

    @Test
    void testValidInferAndTrainInputs() throws Exception {
        assertValid(VALID_INFER_XOR);
        assertValid(VALID_TRAIN_XOR);
    }

    @Test
    void testValidInferAllowsNonSoftmaxLastLayerAndExtraFields() throws Exception {
        String json =
                "{"
                + "\"mode\":\"infer\","
                + "\"extraIgnored\":\"hello\","
                + "\"layers\":["
                + "  {\"weights\":[[1.0,2.0]],\"bias\":[[0.0,0.0]],\"activation\":\"sigmoid\",\"comment\":\"ok\"}"
                + "],"
                + "\"inputs\":[[3.0]]"
                + "}";
        assertValid(json);
    }

    // --- E1: malformed input (file/JSON/structure) ---

    @Test
    void testE1UnreadableFile() {
        String missingPath = "does_not_exist_123456789.json";
        ValidationResult result = Validator.validate(missingPath);
        assertFalse(result.isValid());
        assertEquals("E1", result.getErrorCode());
        assertEquals("", result.getErrorAt());
        assertEquals("malformed input", result.getErrorMessage());
    }

    @Test
    void testE1InvalidJsonSyntax() throws Exception {
        assertError("{mode: infer", "E1", "", "malformed input");
    }

    @Test
    void testE1TopLevelNotObject() throws Exception {
        assertError("[1, 2, 3]", "E1", "", "malformed input");
        assertError("\"just a string\"", "E1", "", "malformed input");
    }

    @Test
    void testE1MissingOrInvalidMode() throws Exception {
        assertError(VALID_INFER_XOR.replace("\"mode\":\"infer\",", ""), "E1", "", "malformed input");
        assertError(VALID_INFER_XOR.replace("\"infer\"", "\"eval\""), "E1", "", "malformed input");
        assertError(VALID_INFER_XOR.replace("\"infer\"", "123"), "E1", "", "malformed input");
    }

    @Test
    void testE1MissingEmptyOrBadLayers() throws Exception {
        assertError("{\"mode\":\"infer\",\"inputs\":[[1]]}", "E1", "", "malformed input");
        assertError("{\"mode\":\"infer\",\"layers\":[],\"inputs\":[[1]]}", "E1", "", "malformed input");
        assertError("{\"mode\":\"infer\",\"layers\":\"bad\",\"inputs\":[[1]]}", "E1", "", "malformed input");
        assertError("{\"mode\":\"infer\",\"layers\":[42],\"inputs\":[[1]]}", "E1", "", "malformed input");
    }

    @Test
    void testE1LayerMissingFieldsOrNonStringActivation() throws Exception {
        assertError("{\"mode\":\"infer\",\"layers\":[{\"bias\":[[0]],\"activation\":\"relu\"}],\"inputs\":[[1]]}",
                "E1", "", "malformed input");
        assertError("{\"mode\":\"infer\",\"layers\":[{\"weights\":[[1]],\"activation\":\"relu\"}],\"inputs\":[[1]]}",
                "E1", "", "malformed input");
        assertError("{\"mode\":\"infer\",\"layers\":[{\"weights\":[[1]],\"bias\":[[0]]}],\"inputs\":[[1]]}",
                "E1", "", "malformed input");
        assertError("{\"mode\":\"infer\",\"layers\":[{\"weights\":[[1]],\"bias\":[[0]],\"activation\":123}],\"inputs\":[[1]]}",
                "E1", "", "malformed input");
    }

    @Test
    void testE1MissingInputs() throws Exception {
        String json = "{\"mode\":\"infer\",\"layers\":[{\"weights\":[[1]],\"bias\":[[0]],\"activation\":\"relu\"}]}";
        assertError(json, "E1", "", "malformed input");
    }

    @Test
    void testE1MissingTrainOnlyFields() throws Exception {
        assertError(VALID_TRAIN_XOR.replace("\"labels\":[0,1,1,0],", ""), "E1", "", "malformed input");
        assertError(VALID_TRAIN_XOR.replace("\"learningRate\":0.1,", ""), "E1", "", "malformed input");
        assertError(VALID_TRAIN_XOR.replace("\"epochs\":3,", ""), "E1", "", "malformed input");
        assertError(VALID_TRAIN_XOR.replace(",\"batchSize\":3", ""), "E1", "", "malformed input");
    }

    // --- E6: invalid matrix ---

    @Test
    void testE6InvalidInputsMatrix() throws Exception {
        assertError(VALID_INFER_XOR.replace("[[0,0],[0,1],[1,0],[1,1]]", "[0,0]"),
                "E6", "inputs", "invalid matrix");
        assertError(VALID_INFER_XOR.replace("[[0,0],[0,1],[1,0],[1,1]]", "[]"),
                "E6", "inputs", "invalid matrix");
        assertError(VALID_INFER_XOR.replace("[[0,0],[0,1],[1,0],[1,1]]", "[[]]"),
                "E6", "inputs", "invalid matrix");
        assertError(VALID_INFER_XOR.replace("[[0,0],[0,1],[1,0],[1,1]]", "[[0,0],[1]]"),
                "E6", "inputs", "invalid matrix");
        assertError(VALID_INFER_XOR.replace("[[0,0],[0,1],[1,0],[1,1]]", "[[0,\"bad\"]]"),
                "E6", "inputs", "invalid matrix");
    }

    @Test
    void testE6InvalidWeightsAndBiasMatrices() throws Exception {
        String badWeights = VALID_INFER_XOR.replace("[[0.5,-0.5,1.0],[0.5,0.5,-1.0]]", "[1,2]");
        assertError(badWeights, "E6", "layers[0].weights", "invalid matrix");

        String jaggedWeights = VALID_INFER_XOR.replace("[[1,-1],[-1,1],[0.5,0.5]]", "[[1,-1],[-1],[0.5,0.5]]");
        assertError(jaggedWeights, "E6", "layers[1].weights", "invalid matrix");

        String badBias = VALID_INFER_XOR.replace("[[0,0,0.5]]", "[0,0,0.5]");
        assertError(badBias, "E6", "layers[0].bias", "invalid matrix");

        String nullBias = VALID_INFER_XOR.replace("[[0,0]]", "[[0,null]]");
        assertError(nullBias, "E6", "layers[1].bias", "invalid matrix");
    }

    // --- E2: unknown activation ---

    @Test
    void testE2UnknownActivation() throws Exception {
        String json = VALID_TRAIN_XOR.replace("\"relu\"", "\"gelu\"");
        assertError(json, "E2", "layers[0].activation", "unknown activation 'gelu'");

        String json2 = VALID_INFER_XOR.replace("\"softmax\"", "\"tanh\"");
        assertError(json2, "E2", "layers[1].activation", "unknown activation 'tanh'");
    }

    // --- E5: softmax placement ---

    @Test
    void testE5SoftmaxBeforeLastLayer() throws Exception {
        String json = VALID_TRAIN_XOR.replace("\"relu\"", "\"softmax\"");
        assertError(json, "E5", "layers[0].activation", "softmax must be the last activation");
    }

    @Test
    void testE5TrainRequiresSoftmaxOutput() throws Exception {
        String json = VALID_TRAIN_XOR.replace("\"softmax\"", "\"sigmoid\"");
        assertError(json, "E5", "layers[1].activation", "train requires a softmax output");
    }

    // --- E7: dimension mismatch ---

    @Test
    void testE7WeightsRowsMismatchWithInputsAndPreviousLayer() throws Exception {
        String badLayer0 = VALID_INFER_XOR.replace(
                "[[0.5,-0.5,1.0],[0.5,0.5,-1.0]]",
                "[[0.5,-0.5,1.0],[0.5,0.5,-1.0],[0.1,0.2,0.3]]");
        assertError(badLayer0, "E7", "layers[0].weights", "dimension mismatch: expected 2 rows, got 3");

        String badLayer1 = VALID_INFER_XOR.replace(
                "[[1,-1],[-1,1],[0.5,0.5]]",
                "[[1,-1],[-1,1]]");
        assertError(badLayer1, "E7", "layers[1].weights", "dimension mismatch: expected 3 rows, got 2");
    }

    @Test
    void testE7BiasShapeMismatch() throws Exception {
        String wrongCols = VALID_TRAIN_XOR.replace("\"bias\":[[0,0]]", "\"bias\":[[0,0,0]]");
        assertError(wrongCols, "E7", "layers[1].bias", "dimension mismatch: expected (1x2), got (1x3)");

        String wrongRows = VALID_TRAIN_XOR.replace("\"bias\":[[0,0,0.5]]", "\"bias\":[[0,0,0.5],[0,0,0.5]]");
        assertError(wrongRows, "E7", "layers[0].bias", "dimension mismatch: expected (1x3), got (2x3)");
    }

    // --- E3: bad hyper-parameters ---

    @Test
    void testE3BadLearningRate() throws Exception {
        assertError(VALID_TRAIN_XOR.replace("0.1", "0"),
                "E3", "learningRate", "bad hyper-parameter 'learningRate'");
        assertError(VALID_TRAIN_XOR.replace("0.1", "-0.05"),
                "E3", "learningRate", "bad hyper-parameter 'learningRate'");
        assertError(VALID_TRAIN_XOR.replace("0.1", "\"0.1\""),
                "E3", "learningRate", "bad hyper-parameter 'learningRate'");
    }

    @Test
    void testE3BadEpochs() throws Exception {
        assertError(VALID_TRAIN_XOR.replace("\"epochs\":3", "\"epochs\":0"),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
        assertError(VALID_TRAIN_XOR.replace("\"epochs\":3", "\"epochs\":-2"),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
        assertError(VALID_TRAIN_XOR.replace("\"epochs\":3", "\"epochs\":1.5"),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
        assertError(VALID_TRAIN_XOR.replace("\"epochs\":3", "\"epochs\":\"3\""),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
    }

    @Test
    void testE3BadBatchSize() throws Exception {
        assertError(VALID_TRAIN_XOR.replace("\"batchSize\":3", "\"batchSize\":0"),
                "E3", "batchSize", "bad hyper-parameter 'batchSize'");
        assertError(VALID_TRAIN_XOR.replace("\"batchSize\":3", "\"batchSize\":-1"),
                "E3", "batchSize", "bad hyper-parameter 'batchSize'");
        assertError(VALID_TRAIN_XOR.replace("\"batchSize\":3", "\"batchSize\":2.5"),
                "E3", "batchSize", "bad hyper-parameter 'batchSize'");
    }

    // --- E4: labels ---

    @Test
    void testE4LabelsLengthMismatch() throws Exception {
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "[0,1,1]"),
                "E4", "labels", "labels do not match inputs");
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "[0,1,1,0,1]"),
                "E4", "labels", "labels do not match inputs");
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "\"oops\""),
                "E4", "labels", "labels do not match inputs");
    }

    @Test
    void testE4BadLabelValues() throws Exception {
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "[0,1,2,0]"),
                "E4", "labels[2]", "bad label");
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "[-1,1,1,0]"),
                "E4", "labels[0]", "bad label");
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "[0,1.5,1,0]"),
                "E4", "labels[1]", "bad label");
        assertError(VALID_TRAIN_XOR.replace("[0,1,1,0]", "[0,1,1,\"0\"]"),
                "E4", "labels[3]", "bad label");
    }

    // --- Validation order precedence ---

    @Test
    void testOrderLayer0ActivationBeforeLayer1Bias() throws Exception {
        // Matches Section 6.2 example: gelu at layer 0 + wrong bias at layer 1 -> E2 at layers[0].activation
        String json = VALID_TRAIN_XOR
                .replace("\"relu\"", "\"gelu\"")
                .replace("\"bias\":[[0,0]]", "\"bias\":[[0]]");
        assertError(json, "E2", "layers[0].activation", "unknown activation 'gelu'");
    }

    @Test
    void testOrderInputsBeforeLayerChecks() throws Exception {
        String json = VALID_INFER_XOR
                .replace("[[0,0],[0,1],[1,0],[1,1]]", "[1,2]")
                .replace("\"relu\"", "\"gelu\"");
        assertError(json, "E6", "inputs", "invalid matrix");
    }

    @Test
    void testOrderLastActivationBeforeHyperParams() throws Exception {
        String json = VALID_TRAIN_XOR
                .replace("\"softmax\"", "\"relu\"")
                .replace("\"learningRate\":0.1", "\"learningRate\":-1");
        assertError(json, "E5", "layers[1].activation", "train requires a softmax output");
    }

    @Test
    void testOrderFirstInvalidLabelReported() throws Exception {
        String json = VALID_TRAIN_XOR.replace("[0,1,1,0]", "[0,5,9,0]");
        assertError(json, "E4", "labels[1]", "bad label");
    }
}