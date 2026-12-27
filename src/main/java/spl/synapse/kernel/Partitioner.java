package spl.synapse.kernel;

import java.util.ArrayList;
import java.util.List;

public final class Partitioner {
    private Partitioner() {
    }

    public static int chunkSize(int units, int numThreads) {
        if (units <= 0) {
            return 1;
        }
        int targetTasks = 4 * numThreads; 
        int roundedUp = (units + targetTasks - 1) / targetTasks;
        return Math.max(1, roundedUp);
    }

    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
        List<KernelTask> ret = new ArrayList<>();
        int chunk = chunkSize(units, numThreads);
        int nextFirst = 0;
        int index = 0;

        while (nextFirst < units) {
            int last = Math.min(nextFirst + chunk - 1, units - 1);
            ret.add(new KernelTask(index, nextFirst, last, body));
            nextFirst = last + 1;
            index++;
        }
        return ret;
    }
}
