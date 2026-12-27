package parser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class ValidatorTest {

    @TempDir
    Path tempDir;

    private Path writeJson(String fileName, String content) throws IOException {
        Path file = tempDir.resolve(fileName);
        Files.write(file, content.getBytes(StandardCharsets.UTF_8));
        return file;
    }

    
    private void assertValidationError(Path file, String expectedCode, String expectedAt, String expectedMessage) {
        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals(expectedCode, ex.getCode(), "Unexpected error code");
        assertEquals(expectedAt, ex.getAt(), "Unexpected error location");
        assertEquals(expectedMessage, ex.getMessage(), "Unexpected error message");
    }

    // ==================== Valid Inputs & Boundary Cases ====================

    @Test
    void validInferenceXorExample() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[0, 0], [0, 1], [1, 0], [1, 1]]"
                + "}";
        Path file = writeJson("valid_infer.json", json);
        InputSpec spec = assertDoesNotThrow(() -> Validator.validate(file));
        assertNotNull(spec);
    }

    @Test
    void validTrainingXorExample() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[0, 0], [0, 1], [1, 0], [1, 1]],"
                + "\"labels\": [0, 1, 1, 0],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 3,"
                + "\"batchSize\": 3"
                + "}";
        Path file = writeJson("valid_train.json", json);
        InputSpec spec = assertDoesNotThrow(() -> Validator.validate(file));
        assertNotNull(spec);
    }

    @Test
    void validSingleLayerInferenceWithSigmoidAndExtraFieldsIgnored() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"extraRootField\": \"ignored\","
                + "\"layers\": ["
                + "  {\"weights\": [[2.0]], \"bias\": [[0.5]], \"activation\": \"sigmoid\", \"extraLayerField\": 99}"
                + "],"
                + "\"inputs\": [[1.0]],"
                + "\"learningRate\": -5,"
                + "\"epochs\": 0"
                + "}";
        Path file = writeJson("valid_single_infer.json", json);
        InputSpec spec = assertDoesNotThrow(() -> Validator.validate(file));
        assertNotNull(spec);
    }

    @Test
    void validTrainingMinimalBoundaryValues() throws Exception {
        // Single layer with softmax, N=1, epochs=1, batchSize=1, label at boundary d_L - 1
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": ["
                + "  {\"weights\": [[1.0, 2.0, 3.0]], \"bias\": [[0.0, 0.0, 0.0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[4.0]],"
                + "\"labels\": [2],"
                + "\"learningRate\": 1e-6,"
                + "\"epochs\": 1,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("valid_train_boundary.json", json);
        InputSpec spec = assertDoesNotThrow(() -> Validator.validate(file));
        assertNotNull(spec);
    }

    // ==================== E1: Malformed Input ====================

    @Test
    void e1_nonExistentFile() {
        Path missing = tempDir.resolve("does_not_exist.json");
        assertValidationError(missing, "E1", "", "malformed input");
    }

    @Test
    void e1_invalidJsonSyntax() throws Exception {
        Path file = writeJson("broken.json", "{ \"mode\": \"infer\", ");
        assertValidationError(file, "E1", "", "malformed input");
    }

    @Test
    void e1_topLevelNotObject() throws Exception {
        Path file = writeJson("array_root.json", "[1, 2, 3]");
        assertValidationError(file, "E1", "", "malformed input");
    }

    @Test
    void e1_missingMode() throws Exception {
        String json = "{"
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("no_mode.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_invalidModeValue() throws Exception {
        String json = "{"
                + "\"mode\": \"evaluate\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("bad_mode.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_nonStringMode() throws Exception {
        String json = "{"
                + "\"mode\": 123,"
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("num_mode.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_missingLayers() throws Exception {
        String json = "{\"mode\": \"infer\", \"inputs\": [[1]]}";
        assertValidationError(writeJson("no_layers.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_emptyLayersArray() throws Exception {
        String json = "{\"mode\": \"infer\", \"layers\": [], \"inputs\": [[1]]}";
        assertValidationError(writeJson("empty_layers.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_layerNotObject() throws Exception {
        String json = "{\"mode\": \"infer\", \"layers\": [\"notAnObject\"], \"inputs\": [[1]]}";
        assertValidationError(writeJson("layer_not_obj.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_layerMissingWeights() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("no_weights.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_layerMissingBias() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("no_bias.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_layerMissingActivation() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]]}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("no_activation.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_layerActivationNotString() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": 42}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("num_activation.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_missingInputs() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}]"
                + "}";
        assertValidationError(writeJson("no_inputs.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_trainMissingLabels() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("train_no_labels.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_trainMissingLearningRate() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("train_no_lr.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_trainMissingEpochs() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0.1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("train_no_epochs.json", json), "E1", "", "malformed input");
    }

    @Test
    void e1_trainMissingBatchSize() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 1"
                + "}";
        assertValidationError(writeJson("train_no_batch.json", json), "E1", "", "malformed input");
    }

    // ==================== E6: Invalid Matrix ====================

    @Test
    void e6_inputsEmptyArray() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": []"
                + "}";
        assertValidationError(writeJson("e6_empty_inputs.json", json), "E6", "inputs", "invalid matrix");
    }

    @Test
    void e6_inputsOneDimensionalArray() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [1, 2]"
                + "}";
        assertValidationError(writeJson("e6_1d_inputs.json", json), "E6", "inputs", "invalid matrix");
    }

    @Test
    void e6_inputsEmptyRow() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[]]"
                + "}";
        assertValidationError(writeJson("e6_empty_row.json", json), "E6", "inputs", "invalid matrix");
    }

    @Test
    void e6_inputsRaggedRows() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1], [2]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1, 2], [3]]"
                + "}";
        assertValidationError(writeJson("e6_ragged_inputs.json", json), "E6", "inputs", "invalid matrix");
    }

    @Test
    void e6_inputsNonNumericElement() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1], [2]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1, \"bad\"]]"
                + "}";
        assertValidationError(writeJson("e6_str_inputs.json", json), "E6", "inputs", "invalid matrix");
    }

    @Test
    void e6_layerWeightsInvalidMatrix() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [1, 2], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e6_weights_1d.json", json), "E6", "layers[0].weights", "invalid matrix");
    }

    @Test
    void e6_layerBiasInvalidMatrix() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1], [1]], \"bias\": [0], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e6_bias_1d.json", json), "E6", "layers[1].bias", "invalid matrix");
    }

    // ==================== E2: Unknown Activation ====================

    @Test
    void e2_unknownActivationFirstLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"gelu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e2_layer0.json", json),
                "E2", "layers[0].activation", "unknown activation 'gelu'");
    }

    @Test
    void e2_unknownActivationSecondLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"tanh\"}"
                + "],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e2_layer1.json", json),
                "E2", "layers[1].activation", "unknown activation 'tanh'");
    }

    @Test
    void e2_caseSensitiveActivationName() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"ReLU\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e2_case.json", json),
                "E2", "layers[0].activation", "unknown activation 'ReLU'");
    }

    // ==================== E5: Softmax Rules ====================

    @Test
    void e5_softmaxBeforeLastLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"softmax\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[0, 0]]"
                + "}";
        assertValidationError(writeJson("e5_not_last.json", json),
                "E5", "layers[0].activation", "softmax must be the last activation");
    }

    @Test
    void e5_trainRequiresSoftmaxLastLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0, 0]], \"activation\": \"sigmoid\"}"
                + "],"
                + "\"inputs\": [[0, 0]],"
                + "\"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e5_train_softmax.json", json),
                "E5", "layers[1].activation", "train requires a softmax output");
    }

    // ==================== E7: Dimension Mismatch ====================

    @Test
    void e7_firstLayerWeightsRowsMismatch() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1], [2], [3]], \"bias\": [[0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1, 2]]"
                + "}";
        assertValidationError(writeJson("e7_rows_l0.json", json),
                "E7", "layers[0].weights", "dimension mismatch: expected 2 rows, got 3");
    }

    @Test
    void e7_secondLayerWeightsRowsMismatch() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1, 2, 3]], \"bias\": [[0, 0, 0]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1, 2], [3, 4]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e7_rows_l1.json", json),
                "E7", "layers[1].weights", "dimension mismatch: expected 3 rows, got 2");
    }

    @Test
    void e7_biasColumnMismatch() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0, 0, 0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[0, 0]],"
                + "\"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e7_bias_cols.json", json),
                "E7", "layers[1].bias", "dimension mismatch: expected (1x2), got (1x3)");
    }

    @Test
    void e7_biasRowCountNotOne() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0], [0, 0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("e7_bias_rows.json", json),
                "E7", "layers[0].bias", "dimension mismatch: expected (1x2), got (2x2)");
    }

    // ==================== E3: Bad Hyper-parameters ====================

    @Test
    void e3_learningRateZero() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e3_lr_zero.json", json),
                "E3", "learningRate", "bad hyper-parameter 'learningRate'");
    }

    @Test
    void e3_learningRateNegative() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": -0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e3_lr_neg.json", json),
                "E3", "learningRate", "bad hyper-parameter 'learningRate'");
    }

    @Test
    void e3_learningRateNotNumber() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": \"0.1\", \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e3_lr_str.json", json),
                "E3", "learningRate", "bad hyper-parameter 'learningRate'");
    }

    @Test
    void e3_epochsZero() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 0, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e3_epochs_zero.json", json),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
    }

    @Test
    void e3_epochsNonInteger() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 2.5, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e3_epochs_float.json", json),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
    }

    @Test
    void e3_batchSizeZero() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 0"
                + "}";
        assertValidationError(writeJson("e3_batch_zero.json", json),
                "E3", "batchSize", "bad hyper-parameter 'batchSize'");
    }

    @Test
    void e3_batchSizeNonInteger() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]], \"labels\": [0],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1.5"
                + "}";
        assertValidationError(writeJson("e3_batch_float.json", json),
                "E3", "batchSize", "bad hyper-parameter 'batchSize'");
    }

    // ==================== E4: Label Errors ====================

    @Test
    void e4_labelsCountMismatch() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1], [2], [3]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e4_count.json", json),
                "E4", "labels", "labels do not match inputs");
    }

    @Test
    void e4_labelsEmptyArray() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]],"
                + "\"labels\": [],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e4_empty.json", json),
                "E4", "labels", "labels do not match inputs");
    }

    @Test
    void e4_labelOutOfUpperBound() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[0, 0], [0, 1], [1, 0], [1, 1]],"
                + "\"labels\": [0, 1, 2, 0],"
                + "\"learningRate\": 0.1, \"epochs\": 3, \"batchSize\": 3"
                + "}";
        assertValidationError(writeJson("e4_upper.json", json),
                "E4", "labels[2]", "bad label");
    }

    @Test
    void e4_labelNegative() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1], [2]],"
                + "\"labels\": [0, -1],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e4_neg.json", json),
                "E4", "labels[1]", "bad label");
    }

    @Test
    void e4_labelNonInteger() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1], [2]],"
                + "\"labels\": [0, 0.5],"
                + "\"learningRate\": 0.1, \"epochs\": 1, \"batchSize\": 1"
                + "}";
        assertValidationError(writeJson("e4_float.json", json),
                "E4", "labels[1]", "bad label");
    }

    // ==================== Validation Order Precedence ====================

    @Test
    void order_layer0CheckedBeforeLayer1() throws Exception {
        // Spec example: layer 0 has unknown activation "gelu" (E2), layer 1 has bad bias [[0]] (E7)
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], \"bias\": [[0, 0, 0.5]], \"activation\": \"gelu\"},"
                + "  {\"weights\": [[1, -1], [-1, 1], [0.5, 0.5]], \"bias\": [[0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[0, 0]]"
                + "}";
        assertValidationError(writeJson("order_l0_before_l1.json", json),
                "E2", "layers[0].activation", "unknown activation 'gelu'");
    }

    @Test
    void order_layer0ActivationBeforeLayer1InvalidMatrix() throws Exception {
        // Layer 0 E2 must be reported before Layer 1 E6
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1]], \"bias\": [[0]], \"activation\": \"badact\"},"
                + "  {\"weights\": [[1]], \"bias\": [0], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[1]]"
                + "}";
        assertValidationError(writeJson("order_l0_e2_before_l1_e6.json", json),
                "E2", "layers[0].activation", "unknown activation 'badact'");
    }

    @Test
    void order_trainSoftmaxBeforeHyperParametersAndLabels() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1]],"
                + "\"labels\": [99, 99],"
                + "\"learningRate\": -1, \"epochs\": 0, \"batchSize\": 0"
                + "}";
        assertValidationError(writeJson("order_train_e5.json", json),
                "E5", "layers[0].activation", "train requires a softmax output");
    }

    @Test
    void order_hyperParametersCheckedInOrderBeforeLabels() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1, 2]], \"bias\": [[0, 0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1]],"
                + "\"labels\": [99, 99],"
                + "\"learningRate\": 0.1, \"epochs\": 0, \"batchSize\": -1"
                + "}";
        assertValidationError(writeJson("order_e3_epochs.json", json),
                "E3", "epochs", "bad hyper-parameter 'epochs'");
    }
}