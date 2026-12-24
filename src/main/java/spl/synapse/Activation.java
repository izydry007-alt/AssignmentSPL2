package spl.synapse;

public enum Activation {
    RELU("relu"),
    SIGMOID("sigmoid"),
    SOFTMAX("softmax");

    private final String jsonName;

    Activation(String jsonName) {
        this.jsonName = jsonName;
    }

    public String jsonName() {
        return jsonName;
    }

    public static Activation fromName(String s) {
        for (Activation a : values()) {
            if (a.jsonName.equals(s)) {
                return a;
            }
        }
        return null;
    }

    public boolean isElementwise() {
        return this != SOFTMAX;
    }

    public double apply(double z) {
<<<<<<< HEAD
        switch (this) {
            case RELU:
                return Math.max(0.0, z);
            case SIGMOID:
                return 1.0 / (1.0 + StrictMath.exp(-z));
            case SOFTMAX:
            default:
                throw new UnsupportedOperationException("Softmax must be applied row-wise");
        }
        
    }

    public double derivative(double z, double a) {
        switch (this) {
            case RELU:
                return z > 0 ? 1.0 : 0.0;
            case SIGMOID:
                return a * (1.0 - a);
            case SOFTMAX:
            default:
                throw new UnsupportedOperationException("Softmax does not have a well-defined derivative");
        }
    }

    public static void softmaxRow(double[] z, double[] out) {
        if (z.length != out.length) {
            throw new IllegalArgumentException("Input and output arrays must have the same length");
        }
        if (z.length == 0) {
            return;
        }

        double m = z[0];
        for (int k = 1; k < z.length; k++) {
            if (z[k] > m) {
                m = z[k];
            }
        }

        double sum = 0.0;
        for (int k = 0; k < z.length; k++) {
            double e = StrictMath.exp(z[k] - m);
            out[k] = e;
            sum += e;
        }

        for (int k = 0; k < z.length; k++) {
            out[k] /= sum;
        }
    } 
=======
        throw new UnsupportedOperationException("Not implemented");
    }

    public double derivative(double z, double a) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static void softmaxRow(double[] z, double[] out) {
        throw new UnsupportedOperationException("Not implemented");
    }
>>>>>>> origin/izhar
}
