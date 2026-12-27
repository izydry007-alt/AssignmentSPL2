package spl.synapse;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Partitioner;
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
        List<KernelTask> tasks = Partitioner.split(units, numThreads, body);
        List<Runnable> runnableTasks = new ArrayList<>();
        for(KernelTask task: tasks){
            runnableTasks.add(task);
        }
        
        boolean failed = false; 
        try{
            executor.submitAll(runnableTasks);
        }
        catch(InterruptedException e){
            failed = true;
        }
        if(!failed){
            log.tasks(this.batch, this.epoch, this.step, kernel,target,tasks);
        }
        this.batch = batch + 1;
    }
}
