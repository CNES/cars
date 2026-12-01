.. _orchestrator_concept:

============
Orchestrator
============

.. role:: raw-html(raw)
   :format: html


Goals
-----

The *orchestrator* is the central element of CARS concepts.
It is the component that executes the computations declared by the *applications* on any given *computing technology*, and manages the results and intermediate values available in *CarsDatasets*.

Applications never run heavy computations directly: they declare tasks (one per tile of a *CarsDataset*) and register the *CarsDatasets* they want to keep.
The *orchestrator* then runs these tasks on the *cluster*, receives the computed tiles and saves them, stores them in memory, or discards them.
It also retries tiles that were not computed correctly when needed, collects the metadata given by the applications, monitors the progress of the tiles, and cleans up temporary files or folders at the end of the run.


Details
-------

The *orchestrator* is unique and can be instantiated for each pipeline:

.. sourcecode:: python

        with orchestrator.Orchestrator(orchestrator_conf=orchestrator_conf) as orchestrator:

The execution of computations is split in two phases:

1. **Declaration:** applications create tasks with the *cluster*, and register their *CarsDatasets* through the ``add_to_*_lists`` functions 
of the *orchestrator* (``add_to_save_lists``, ``add_to_replace_lists`` and ``add_to_compute_lists``). 
They tell the *orchestrator* what to do with the tiles once computed: save them to disk, put them back in the *CarsDataset*, or only compute them.

2. **Computation:** the tasks are actually run when a *breakpoint* is reached, whether manually or automatically.

.. note::

    **Breakpoint:** ``orchestrator.breakpoint()`` computes everything that has been registered since the previous breakpoint: the *orchestrator* submits the declared tasks to the *cluster*,
    saves or replaces each tile as soon as it is received, and then empties the registries.
    Pipelines place breakpoints where a result is needed in the main process, for example to create a new parallelization tiling if the next step requires new margins or a different resolution.
    A last breakpoint is automatically triggered when leaving the ``with`` block, before the *cluster* is closed and temporary files are removed.
    In ``sequential`` mode, tasks are run at declaration time.

An Orchestrator's main components are:

.. toctree::
   :hidden:
   :maxdepth: 2

   cluster
   registries

* the :ref:`Cluster <cluster_concept>`: how tasks are declared, scheduled and executed.
* the :ref:`Registries <registries_concept>`: how computed tiles are saved or kept.
* a dictionary, saved by default to ``metadata.yaml`` containing information given by applications


Progress tracking
-----------------

The *orchestrator* also reports the progress of the computations to the ``ProgressTree``, which drives the progress bars displayed in the terminal.
The *orchestrator* does not know the pipelines: it only counts tiles, and the ``ProgressTree`` turns these counts into a weighted progress.

**Declaration by the pipelines**

A pipeline registers its work in the ``ProgressTree`` before computing anything: it creates a pipeline (``begin_pipeline``), which has one progress bar, then registers *tasks* under it (``register_task``).
Each task has a ``weight``, its share of the pipeline bar, and ``expected_runs``, the number of times (full batches) the *orchestrator* is expected to compute it.

Before computing a step, the pipeline associates it with the *orchestrator* through ``orchestrator.set_target_task(task_id)``:

.. sourcecode:: python

    # applications declare their tasks, then a breakpoint computes them
    self.cars_orchestrator.set_target_task(self.task_ids["disparity_to_depth_maps"])

**Counting and reporting by the orchestrator**

When a *breakpoint* computes the declared tasks (via ``compute_futures``), if a target task is set, the *orchestrator* sends the following events with ``ProgressTree.notify``:

* ``started``, with the total number of tiles to compute (the number of *future* objects returned by ``cluster.start_tasks``)
* ``progressed``, any time a tile is received from ``cluster.future_iterator``, whether or not it failed
* ``retries``, with the number of tiles that were not computed during the first pass. The progress is pushed back by the share of these tiles, as they are computed again
* ``failed``, with the number of tiles that still were not computed after the retry, when the pipeline goes on without them
* ``completed``, at the end of the computation

The progress of a task is the fraction of tiles received, multiplied by its ``weight`` divided by its ``expected_runs``. A task computed in several breakpoints (several runs) fills its share step by step.
When a task is completed, its share is filled completely, and the pipeline is completed once all its tasks have completed their expected runs.
If no target task is set or no ``ProgressTree`` is available, the notifications are just skipped.

