.. _software_conception:

.. role:: raw-html(raw)
   :format: html

===================
Software conception
===================

The overall CARS pipeline has already been described on the :ref:`Technical Foundations <technical_foundations>` section. 
This section focuses on the core mechanisms of CARS. 

The main concepts and their interactions can be described with the following diagram. 
The diagram shows a simplified execution of the core CARS pipeline : surface_modeling. 
It focuses on the way data is computed.
The diagram follows two steps of a CARS run : initialisation and computing.

**Initialisation**

At first, CARS launches the :ref:`pipeline <pipeline_concept>`. The pipeline creates all required :ref:`applications <application>` 
and the :ref:`orchestrator <orchestrator_concept>`. 

Then the pipeline run the applications sequentially. Every application is executed in a short time because **the main tasks 
don't run during this step : they are given to the orchestrator to be executed later.**

The structure of the result is initialised with a :ref:`CarsDataset <cars_dataset>` : it already has the accurate size and 
metadata but is empty for now. The last application requests to the orchestrator to have its CarsDataset saved in a file 
when it is computed. This request is saved in the registry of the orchestrator.

.. figure:: ../../images/cars_architecture_overview_init.png
    :align: center
    :alt: Cars Framework

**Execution**

When the pipeline finish (at the beginning of CARS run), it gives a signal to the orchestrator to start computing delayed tasks.
The orchestrator asks the registry what needs to be computed. The registry asks the cluster to fill the final CarsDataset 
(in ground geomtry). The cluster identifies the needed task as rasterisation. Then it builds a graph of all dependant 
tasks : triangulation which depends on dense_matching which depends on resampling.

Then the tasks can begin and are distributed on all available workers. A delayed task is launched everytime a core is available and
their dependant tasks are done.

.. figure:: ../../images/cars_architecture_overview_execution.png
    :align: center
    :alt: Cars Framework


The following pages detail one by one the CARS key concepts : 


.. toctree::
   :caption: Concepts
   :maxdepth: 1

   application
   pipeline
   orchestrator
   carsdataset