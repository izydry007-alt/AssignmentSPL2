package spl.synapse;

import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.UnitRange;

public final class BatchRunner {
    private TiredExecutor executor; 
    private int numThreads; 
    private SchedulingLog log; 
    private int epoch; 
    private int step; 
    private int batch; 
    public BatchRunner(TiredExecutor executor, int numThreads, SchedulingLog log) {
        this.executor = executor; 
        this.numThreads = numThreads; 
        this.log = log; 
        this.batch = 0;

    }

    public void setPosition(int epoch, int step) {
        this.epoch = epoch;
        this.step = step; 
    }

    public void run(KernelType kernel, String target, int units, UnitRange body){
        Partitioner part = new Partitioner();
        List<KernelTask> tasks = part.split(units, numThreads, body)
        executor.submitAll(tasks);
        log.tasks(this.batch, this.epoch, this.step, kernel,target,tasks);
        this.batch = batch + 1;
    }
}
