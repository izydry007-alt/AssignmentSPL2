package spl.synapse.kernel;

import java.util.List;

public final class Partitioner {
    private Partitioner() {
<<<<<<< HEAD
        throw new UnsupportedOperationException("Not implemented");
    }

    public static int chunkSize(int units, int numThreads) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
        throw new UnsupportedOperationException("Not implemented");
=======
        this; 
    }

    public static int chunkSize(int units, int numThreads) {
        int roundedUp = calc(units,numThreads); 
        if(roundedUp > 1){return roundedUp;}
        else{return 1;}
    }

    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
        List<KernelTask> ret = new List<KernelTask>;
        int chunkSize = chunkSize(units, numThreads); 
        int nextFirst = 0;
        int index = 0;
        boolean flag = true;
        while(flag){
            if(nextFirst + chunkSize >= units){
                ret.add(new KernelTask(index,nextFirst,units - 1, body));
                flag = false;
            }
            else{
                ret.add(new KernelTask(index,nextFirst, nextFirst + chunkSize, body));
                nextFirst = nextFirst + chunkSize + 1;
            }
        }
        return ret;
    }

    public static int calc(int units, int numThreads){
        double num = (units / 1.0) / numThreads;
        int truncated = (int) num;
        int roundedUp = (num > truncated) ? truncated + 1 : truncated;
        return roundedUp; 
>>>>>>> origin/izhar
    }
}
