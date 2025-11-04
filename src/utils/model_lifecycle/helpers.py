import logging
import pandas as pd
from pathlib import Path
from model_lifecycle_helpers.utils.mlflow.operations import get_experiment_runs


def wrapper_bootstrap(
    model_manager,
    wrapper_name,
):
    default_artifact_name="model_settings"

    # Retrieve the model-settings.json artifact template(dict)
    artifact_template = model_manager.wrappers.generate_wrapper_artifact(
    wrapper_name=wrapper_name,
    artifact_name=default_artifact_name,
    )
    
    # Generate the artifact and retrieve its path
    _ = model_manager.artifacts.build_from_template(
    template_dict=artifact_template,
    model_name=model_manager.model_config['model_name'],
    )
    
    # Build model artifacts Path var
    model_local_path = Path(
        model_manager.defaults['models']['local_path'].format(model_id=model_manager.experiment.experiment_id)
    )
    local_artifacts_path = model_local_path.joinpath(model_manager.defaults['artifacts']['model_artifact_path'])
                                                   
    return local_artifacts_path


def get_last_run(
    model_manager,
    wrapper_name
):
    # Set filter_string to get the last successful run
    filter_string = f"""
        attributes.status = 'FINISHED' AND
        tags.wrapper_type = '{model_manager.wrappers.wrappers_config[wrapper_name]['type']}'
        """

    # Get last sucessful run from the experiment
    runs = get_experiment_runs(
        experiment_names=[model_manager.experiment.name],
        filter_string=filter_string,
        order_by=["start_time DESC"],
        max_results=1,
    )

    if runs is None:
        raise ValueError(f"""
        >>> No runs found for wrapper '{wrapper_name}' in experiment '{model_manager.experiment.name}'.
        """)

    # Get the run ID from the last successful run
    return runs.iloc[0]['run_id']


def prepare_input_example(
    config:dict=None,
    train_data:pd.DataFrame=None,
):
    columns_to_keep = config['train_model']['columns_to_keep']
    target_column = config['train_model']['target_column']
    
    train_data = train_data[columns_to_keep]
    train_data = train_data.drop([target_column], axis=1)
    
    sample_size = config['log_model']['sample_size']
    random_state = config['common_params']['random_state']

    sample_input_df = train_data.sample(sample_size, random_state=random_state)
    
    return sample_input_df


def get_model_extra_tags(
    git_remote:str=None,
    execution_dict:dict=None,
    project_name:str=None,
):

    GIT_REMOTE = f"{git_remote}/{project_name}.git"
    GIT_COMMIT = execution_dict["valohai.commit-identifier"]
    VH_EXECUTION_COUNTER = execution_dict["valohai.execution-counter"]
    VH_EXECUTION_ID = execution_dict["valohai.execution-id"]
    VH_PROJECT_NAME = execution_dict["valohai.project-name"]
    PRELOAD = "false"  # String
    logging.info(f">>> {VH_EXECUTION_ID=}")
    logging.info(f">>> {VH_PROJECT_NAME=}")
    logging.info(f">>> {VH_EXECUTION_COUNTER=}")
    logging.info(f">>> {GIT_COMMIT=}")

    model_extra_tags = {
        "model.deploy.env.PRELOAD": PRELOAD,
        "vh_execution_counter": VH_EXECUTION_COUNTER,
        "vh_execution_id": VH_EXECUTION_ID,
        "vh_project_name": VH_PROJECT_NAME,
        "git_commit": GIT_COMMIT,
        "git_remote": GIT_REMOTE,
    }
    return model_extra_tags