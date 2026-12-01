.. _pipeline_concept:

========
Pipeline
========

Overview
========

A **pipeline** defines a processing workflow in the CARS 3D reconstruction framework. It coordinates a sequence of processing steps to transform input data, such as satellite images or existing elevation products, into output products, such as disparity maps, point clouds, or Digital Surface Models (DSMs).

Unlike an :ref:`application <application>`, which implements a specific processing step, a pipeline defines how several applications are configured, organized, and executed to produce the expected results.

A pipeline is responsible for:

* **Workflow definition:** selecting and organizing the processing steps required to generate the requested products.
* **Configuration management:** validating the user configuration, applying default values, and checking consistency between parameters.
* **Application initialization:** instantiating and configuring the applications used by the workflow.
* **Data management:** preparing the inputs and passing intermediate results between applications.
* **Execution coordination:** managing the Orchestrator used to execute application tasks and produce output files.
* **Output management:** organizing generated products, intermediate data, metadata, and output directories.

The pipeline architecture is composed of:

* ``Pipeline``: a factory responsible for registering and instantiating the available pipelines.
* ``PipelineTemplate``: the abstract base class providing common configuration validation mechanisms.
* **Concrete pipelines**: implementations of specific workflows, such as ``TiePointsPipeline``, ``SurfaceModelingPipeline``, and ``DefaultPipeline``.
* **Applications**: processing components instantiated and executed by the pipeline.
* **Orchestrator**: the component coordinating task execution and output management.

Pipelines can also reuse other pipelines to build more complex workflows. This allows specialized processing sequences to be combined while keeping their implementation separated.

The following sections describe the pipeline architecture, its configuration and execution mechanisms, and its interactions with applications and the Orchestrator.


Pipeline architecture
=====================

CARS pipelines rely on a factory-based architecture combined with class inheritance and workflow composition.

The ``Pipeline`` factory is responsible for registering and instantiating concrete pipelines, while ``PipelineTemplate`` defines their common interface and configuration validation mechanisms.

Concrete pipelines inherit from ``PipelineTemplate`` and implement specific processing workflows, such as ``DefaultPipeline``, ``TiePointsPipeline``, and ``SurfaceModelingPipeline``.

The architecture separates three main responsibilities:

* **Pipeline factory:** registers available pipeline implementations and selects the requested pipeline by name.
* **Pipeline template:** provides shared configuration validation mechanisms and defines the interface implemented by concrete pipelines.
* **Concrete pipelines:** validate their configuration, organize processing steps, initialize applications, and coordinate execution.

The ``Pipeline`` factory is independent of the ``PipelineTemplate`` inheritance hierarchy. It instantiates registered concrete pipelines rather than the abstract template.

Concrete pipelines can also instantiate other pipelines to build more complex workflows. For example, ``DefaultPipeline`` coordinates specialized pipelines, while ``SurfaceModelingPipeline`` can use ``TiePointsPipeline`` to generate sparse matches required for geometric refinement.

The pipeline architecture is also independent of the application architecture. Pipelines use the ``Application`` factory to instantiate the processing components required by their workflow, while the Orchestrator manages the execution of the computational tasks declared by these applications.


Pipeline registration and instantiation
=======================================

Pipeline registration
---------------------

The ``Pipeline`` class acts as a factory for all registered CARS pipelines.

Each pipeline is registered using the ``@Pipeline.register()`` decorator, which associates a pipeline name with its concrete implementation.

For example, the Tie Points pipeline is registered as follows:

.. code-block:: python

    @Pipeline.register("tie_points")
    class TiePointsPipeline(PipelineTemplate):
        ...

The decorator registers the class in ``Pipeline.available_pipeline``, allowing it to be instantiated by name.

Unlike the application architecture, the pipeline factory does not use an additional ``short_name`` mechanism. Pipeline implementations are directly registered through the ``Pipeline`` factory.

Pipeline instantiation
----------------------

When CARS is launched, the requested pipeline is determined from the user configuration.

The following simplified excerpt illustrates the selection performed by the CARS entry point:

.. code-block:: python

    pipeline_name = config.get("pipeline", "default")

    if not isinstance(pipeline_name, str):
        pipeline_name = "default"

    used_pipeline = Pipeline(
        pipeline_name,
        config,
        config_dir,
    )

The ``Pipeline`` factory retrieves the corresponding implementation from ``Pipeline.available_pipeline`` and instantiates it with the complete configuration.

Internally, ``Pipeline.__new__()`` delegates this operation to ``Pipeline.create_pipeline()``.

The ``config_dir`` parameter identifies the directory containing the configuration file and allows relative input paths to be resolved.

The ``default`` pipeline coordinates the execution of the processing stages selected in the configuration, while standalone pipelines such as ``tie_points`` can be instantiated independently.

The same registration mechanism can be used by external plugins to provide additional pipelines.

.. note::

   The ``pipeline`` configuration parameter can either identify a registered pipeline by name or define a composition of processing stages. When a list or dictionary is provided, CARS selects ``DefaultPipeline`` to interpret the requested workflow. This differs from selecting a standalone pipeline, such as ``tie_points``, directly by name.

PipelineTemplate
================

The ``PipelineTemplate`` class defines the common interface for CARS pipelines.

It is an abstract class that provides shared configuration validation mechanisms and declares the methods that concrete pipelines must implement.

The main interface is summarized below:

.. code-block:: python

    class PipelineTemplate(metaclass=ABCMeta):

        def check_global_schema(self, conf):
            ...

        def check_orchestrator(self, conf):
            ...

        @abstractmethod
        def check_inputs(self, conf, config_dir=None):
            ...

        @abstractmethod
        def check_output(self, conf):
            ...

        @abstractmethod
        def setup_progress_tracking(self, parent_pipeline_id=None):
            ...

        @abstractmethod
        def run(self):
            ...

The methods have the following responsibilities:

* ``check_global_schema()`` validates the overall structure of the configuration, including the main input, output, and optional pipeline parameters.
* ``check_orchestrator()`` validates the Orchestrator configuration and retrieves the effective execution parameters.
* ``check_inputs()`` validates and normalizes the input data configuration.
* ``check_output()`` validates and prepares the output configuration.
* ``setup_progress_tracking()`` registers the pipeline's processing steps in the progress tracking system.
* ``run()`` implements the processing workflow.

The first two methods are implemented by ``PipelineTemplate`` and can be reused by concrete pipelines.

The remaining methods are abstract and must be implemented by each concrete pipeline.

.. note::

   Although ``PipelineTemplate.run()`` is declared without parameters, concrete pipelines may define additional arguments depending on their processing requirements. For example, some pipelines accept resolution parameters, an existing Orchestrator, or information provided by a parent pipeline.


Pipeline configuration
======================

Each pipeline is responsible for validating its configuration and preparing the parameters required by its processing workflow.

Configuration validation is generally performed during pipeline initialization, before executing the processing steps.

Global configuration
--------------------

The ``PipelineTemplate.check_global_schema()`` method validates the general structure of the CARS configuration.

The global configuration contains the following sections:

* ``input``: input data and associated parameters.
* ``output``: output directory, requested products, and output parameters.
* ``orchestrator``: execution backend and resource management parameters.
* ``pipeline``: selection of the pipeline or processing stages to execute.

The ``input`` and ``output`` sections are required, while ``orchestrator`` and ``pipeline`` are optional.

Each pipeline can also have its own configuration section, identified by its registered name.

Pipeline-specific configuration
-------------------------------

Pipeline-specific configuration is generally organized into two sections:

* ``advanced``: parameters controlling the behavior of the pipeline, such as geometric processing options or intermediate data management.
* ``applications``: configuration of the applications used by the pipeline.

For example, the following YAML excerpt illustrates the configuration of the Tie Points pipeline:

.. code-block:: yaml

    pipeline: tie_points

    tie_points:
      advanced:
        save_intermediate_data: false

      applications:
        sparse_matching:
          method: sift

This excerpt focuses on pipeline-specific parameters. The required ``input`` and ``output`` sections are omitted for clarity.

The ``pipeline`` field selects the workflow to execute, while the ``tie_points`` section configures its behavior and applications.

Only the parameters that need to override their default values must be specified.

Configuration validation
------------------------

Each concrete pipeline validates its configuration during initialization.

The validation process generally includes:

1. Checking the global configuration structure.
2. Validating the input and output parameters.
3. Validating the Orchestrator configuration.
4. Checking pipeline-specific advanced parameters.
5. Instantiating and validating the required applications.
6. Checking consistency between application configurations and input data.

For example, ``TiePointsPipeline`` implements these operations through its initialization and configuration checking methods.

Validated parameters and default values are stored in ``self.used_conf``.

This effective configuration contains the parameters used by the pipeline after validation and normalization, including the configurations of its applications.

The exact organization of ``used_conf`` depends on the pipeline implementation. For composed or multi-resolution workflows, configurations may also be organized by processing stage or resolution.

.. note::

   Pipeline configuration and application configuration have different scopes. A pipeline stores its effective configuration in ``used_conf``, while individual applications store their validated parameters in ``used_config``.

   Refer to the dedicated configuration documentation for the complete list of available parameters.


Application initialization
==========================

A pipeline is responsible for selecting and configuring the applications required by its processing workflow.

Applications are generally instantiated during pipeline initialization, after the corresponding configuration parameters have been validated or prepared.

The pipeline uses the ``Application`` factory to create each processing component.

For example, the Tie Points pipeline requires three main applications:

* ``grid_generation`` to generate epipolar rectification grids.
* ``resampling`` to generate rectified epipolar images.
* ``sparse_matching`` to compute sparse correspondences between the images.

These applications are instantiated in ``TiePointsPipeline.check_applications()``.

The following excerpt illustrates this mechanism:

.. code-block:: python

    # Epipolar grid generation
    self.epipolar_grid_generation_application = Application(
        "grid_generation",
        cfg=used_conf.get("grid_generation", {}),
    )

    used_conf["grid_generation"] = (
        self.epipolar_grid_generation_application.get_conf()
    )

    # Image resampling
    self.resampling_application = Application(
        "resampling",
        cfg=used_conf.get("resampling", {}),
    )

    used_conf["resampling"] = (
        self.resampling_application.get_conf()
    )

    # Sparse matching
    self.sparse_matching_app = Application(
        "sparse_matching",
        cfg=used_conf.get("sparse_matching", {}),
    )

    used_conf["sparse_matching"] = (
        self.sparse_matching_app.get_conf()
    )

Each application validates its own configuration during instantiation.

The pipeline then retrieves the effective application configuration using ``get_conf()`` and stores it in its own configuration structure.

This ensures that the pipeline configuration reflects the actual parameters used by its processing components.

A pipeline can also perform additional consistency checks between applications and input data.

For example, ``TiePointsPipeline.check_applications_with_inputs()`` adjusts some sparse matching parameters according to the available elevation data and the selected matching method.

.. important::

   The pipeline is responsible for ensuring consistency between its processing steps, while each application is responsible for validating and executing its specific processing operation.

   Applications should remain reusable independently of the pipeline in which they are instantiated.

Pipeline execution
==================

The ``run()`` method is the main entry point of a concrete pipeline.

It defines the processing workflow by executing the required applications in the appropriate order and managing the intermediate results exchanged between them.

Unlike an application, which implements a specific processing operation, a pipeline coordinates multiple processing steps to produce the expected output products.

The main responsibilities of ``run()`` include:

* Preparing the execution environment.
* Creating or retrieving the Orchestrator.
* Organizing processing operations according to the input data and configuration.
* Calling the required applications and passing their outputs to subsequent processing steps.
* Synchronizing computations when intermediate results must be materialized.
* Managing the generated products and execution metadata.

Orchestrator management
-----------------------

A pipeline uses an Orchestrator to coordinate the computational tasks declared by its applications.

Depending on its implementation, a pipeline can create its own Orchestrator or reuse an existing instance provided by a parent pipeline.

For example, ``TiePointsPipeline`` accepts an optional ``cars_orchestrator`` parameter in its ``run()`` method. If no Orchestrator is provided, it creates one using the validated configuration.

The Orchestrator instance is then passed to the applications executed by the pipeline.

This allows multiple applications to share the same execution environment and enables the Orchestrator to manage dependencies between their computational tasks.

.. note::

   A pipeline is responsible for managing the lifecycle of the Orchestrator it creates. When an Orchestrator is provided by a parent pipeline, its lifecycle remains under the responsibility of that parent. This allows nested pipelines to share the same execution environment without independently managing its resources.


Application chaining
--------------------

A pipeline defines the sequence of application calls and manages the intermediate data exchanged between them.

For example, the Tie Points pipeline chains three main applications:

* ``grid_generation`` generates epipolar rectification grids from sensor images.
* ``resampling`` uses these grids to produce epipolar images.
* ``sparse_matching`` computes sparse correspondences between the epipolar images.

The outputs of one application are passed as inputs to the following processing steps.

These intermediate results can include CarsDatasets, geometric models, metadata, or other data structures required by the workflow.

Applications may return deferred computations rather than immediately computed results. This allows the Orchestrator to manage task dependencies and execute computations through the configured backend.

When a subsequent processing step requires materialized results, the pipeline can synchronize computations through the Orchestrator.

For example:

.. code-block:: python

    cars_orchestrator.breakpoint()

This operation triggers the execution of registered computations and allows the pipeline to continue with operations requiring computed data.

The pipeline is therefore responsible for defining the processing sequence and synchronization points, while the Orchestrator manages task execution and result availability.

.. note::

   Calling an application's ``run()`` method does not necessarily imply that all its computational tasks have completed. The execution behavior depends on the configured backend and the synchronization requirements of the pipeline.

Pipeline composition
====================

CARS supports the composition of multiple pipelines to build more complex processing workflows.

The ``DefaultPipeline`` coordinates the execution of specialized pipelines according to the selected processing stages and the available input data.

For example, it can combine ``SubsamplingPipeline``, ``SurfaceModelingPipeline``, ``MergingPipeline``, ``FillingPipeline``, and ``FormattingPipeline``.

Specialized pipelines can also invoke other pipelines. For example, ``SurfaceModelingPipeline`` can use ``TiePointsPipeline`` to generate sparse correspondences required for geometric refinement.

The default pipeline also supports multi-resolution processing by executing certain processing stages at successive resolutions and managing the corresponding configurations and intermediate results.

Pipeline composition is distinct from application chaining: pipeline composition combines complete processing workflows, while application chaining organizes the individual processing operations within a pipeline.

This organization allows specialized pipelines to be reused independently or combined without duplicating their processing logic.
