.. _cluster_sequential_concept:

==================
Cluster Sequential
==================

**Goals**


The sequential cluster runs every task immediately, one after the other, in the main process.
It is mainly used for debugging, notebooks, tests, or small data.


**Details**

The sequential cluster has no worker, no scheduler and no task graph: everything runs in the main process, and ``delayed`` objects do not exist.
The tasks are executed at the moment an application **declares** them, and the object returned to the application is already the real result,
an ``xarray.Dataset``, a ``pandas.DataFrame`` or a ``CarsDict``, instead of a *delayed* object.

Since everything runs in the main process, this mode can be used with a debugger, and exceptions are raised directly where the task is declared.


**How it works**

The main class is ``SequentialCluster``, which inherits from the ``AbstractCluster`` class. Most of its methods simply return their input:

* ``create_task_wrapped`` returns the function itself, so that calling the builder returned by ``create_task`` runs the task right away.
* ``start_tasks`` returns the list it is given, and ``scatter`` returns the data it is given.
* ``future_iterator`` yields the items of the list one after the other.
* ``get_delayed_type`` returns ``object``, so any object in a *CarsDataset* (except for `None`) is considered as a *delayed* object by the orchestrator.
* ``cleanup`` does nothing.

The execution flow is the following:

.. code-block:: python

    # called by applications
    create_task(func, nout)(args)
        # returns func itself
        create_task_wrapped(func, nout)
        # the task is run right away in the main process,
        # and its result is returned to the application, which fills the CarsDataset(s)
        func(args)

    # called by the orchestrator at a breakpoint
    # returns delayed_list as is: the tasks are already computed
    start_tasks(delayed_list)

    # called by the orchestrator to retrieve the results
    # yields the items of the list one by one, in order
    future_iterator(futures)

The orchestrator then handles the tiles in the same way as with the other clusters (see :ref:`registries_concept`).
