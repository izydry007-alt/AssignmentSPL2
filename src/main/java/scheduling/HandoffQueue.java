package scheduling;

final class HandoffQueue {
    private Runnable item;
<<<<<<< HEAD

    synchronized void put(Runnable task) throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }

    synchronized Runnable take() throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
=======
    

    synchronized void put(Runnable task) throws InterruptedException {
        while(item != null)
            wait();
        item = task; 
        notifyAll(); 
    }

    synchronized Runnable take() throws InterruptedException {
        while(item == null)
            wait();
        Runnable ret = item;
        item = null; 
        notifyAll();
        return ret;
>>>>>>> origin/izhar
    }
}
