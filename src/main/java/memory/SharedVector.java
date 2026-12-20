package memory;

import java.util.concurrent.atomic.AtomicLong;
<<<<<<< HEAD
import java.util.concurrent.locks.ReentrantReadWriteLock;
=======
>>>>>>> origin/main

public class SharedVector {
    private static final AtomicLong NEXT_ID = new AtomicLong();

<<<<<<< HEAD
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
=======
>>>>>>> origin/main
    private final long id = NEXT_ID.getAndIncrement();
    private final double[] vector;

    public SharedVector(int length) {
        this.vector = new double[length];
    }

    public SharedVector(double[] values) {
        this.vector = values.clone();
    }

    public long getId() {
        return id;
    }

    public int length() {
        return vector.length;
    }

    public double get(int index) {
        return vector[index];
    }

    public void set(int index, double value) {
        vector[index] = value;
    }

    public void readLock() {
<<<<<<< HEAD
        lock.readLock().lock();
    }

    public void readUnlock() {
        lock.readLock().unlock();
    }

    public void writeLock() {
        lock.writeLock().lock();
    }

    public void writeUnlock() {
        lock.writeLock().unlock();
    }

    public double[] toArray() {
        readLock();
        try{
            double[] copy = new double[vector.length];
            System.arraycopy(vector, 0, copy, 0, vector.length);
            return copy;
        } finally {
            readUnlock();
        }
=======
        throw new UnsupportedOperationException("Not implemented");
    }

    public void readUnlock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void writeLock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void writeUnlock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public double[] toArray() {
        throw new UnsupportedOperationException("Not implemented");
>>>>>>> origin/main
    }
}
