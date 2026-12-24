package memory;

public class SharedMatrix {
    private final SharedVector[] vectors;

    public SharedMatrix(int rows, int cols) {
<<<<<<< HEAD
        this.vectors = new SharedVector[rows];
        for (int i = 0; i < rows; i++) {
            vectors[i] = new SharedVector(cols);
        }
    }

    public SharedMatrix(double[][] matrix) {
        this.vectors = new SharedVector[matrix.length];
        for (int i = 0; i < matrix.length; i++) {
            vectors[i] = new SharedVector(matrix[i]);
        }

    }

    public SharedMatrix(SharedVector[] rows) {
        this.vectors = rows.clone();
    }

    public SharedVector get(int index) {
        return vectors[index];
    }

    public int length() {
        return vectors.length;
    }

    public int cols() {
        if (vectors.length == 0) {
            return 0;
        }
        return vectors[0].length();
    }

    public SharedMatrix view(int from, int to) {
        if (from < 0 || to > vectors.length || from >= to) {
            throw new IndexOutOfBoundsException("Invalid view range");
        }
        SharedVector[] viewVectors = new SharedVector[to - from];
        System.arraycopy(vectors, from, viewVectors, 0, to - from);
        return new SharedMatrix(viewVectors);
    }

    public double[][] readRowMajor() {
    SharedVector[] sorted = vectors.clone();
    java.util.Arrays.sort(sorted, java.util.Comparator.comparingLong(SharedVector::getId));

    java.util.List<SharedVector> acquired = new java.util.ArrayList<>(sorted.length);
    try {
        for (int i = 0; i < sorted.length; i++) {
            if (i == 0 || sorted[i].getId() != sorted[i - 1].getId()) {
                sorted[i].readLock();
                acquired.add(sorted[i]);
            }
        }
        double[][] result = new double[vectors.length][];
        for (int i = 0; i < vectors.length; i++) {
            result[i] = vectors[i].toArray();
        }
        return result;
    } finally {
        for (int i = acquired.size() - 1; i >= 0; i--) {
            acquired.get(i).readUnlock();
        }
    }
}
}
=======
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedMatrix(double[][] matrix) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedMatrix(SharedVector[] rows) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedVector get(int index) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public int length() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public int cols() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedMatrix view(int from, int to) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public double[][] readRowMajor() {
        throw new UnsupportedOperationException("Not implemented");
    }
}
>>>>>>> origin/izhar
