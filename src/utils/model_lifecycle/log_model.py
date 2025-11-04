import logging
import pandas as pd

from utils.model_lifecycle.helpers import wrapper_bootstrap
from model_lifecycle_helpers.core.model.model import ModelManager

def log_and_register_model(
    config:dict=None,
    model_config_dict:dict=None,
    sample_input:pd.DataFrame=None,
    context_artifacts_dict:dict=None,
    model_extra_tags:dict=None,
):
    ### ---- Load log_model parameters ---- ###
    pip_requirements = config['log_model']['requirements']
    code_paths = config['log_model']['code_paths']
    infer_code_paths = config['log_model']['infer_code_paths']

    ### ---- Instantiate a ModelManager ---- ###
    model_name = config['log_model']['model_manager']['model_name']
    mlflow_server_kind = config['log_model']['model_manager']['mlflow_server_kind']

    model_kwargs = {
        "model_name" : model_name,
        "model_config" : model_config_dict,
        "mlflow_server_kind": mlflow_server_kind,
    }

    my_model = ModelManager(**model_kwargs)
    logging.info(">>> ModelManager instance created.")

    wrapper_name = config['log_model']['wrapper']['wrapper_name']
    custom_wrapper_class = config['log_model']['wrapper']['custom_wrapper_class']

    wrapper_kwargs = {
        'wrapper_name': wrapper_name,
        'custom_wrapper_class': custom_wrapper_class,
    }

    my_model.wrappers.load_wrapper(**wrapper_kwargs)
    logging.info(f">>> Wrapper '{wrapper_name}' successfully loaded.")


    ### ---- Triggers wrapper bootstrap and generated the mandatory artifacts for model deploy ---- ###
    wrapper_artifacts_path = wrapper_bootstrap(
        model_manager = my_model,
        wrapper_name = wrapper_name,
    )

    ### ---- Log the model ---- ###
    logged_model_info = _log_model(
        model_manager=my_model,
        wrapper_name=wrapper_name,
        input_example=sample_input,
        context_artifacts_dict=context_artifacts_dict,
        model_name=model_name,
        extra_tags=model_extra_tags,
        local_artifacts_path=str(wrapper_artifacts_path),
        pip_requirements=pip_requirements,
        code_paths=code_paths,
        infer_code_paths=infer_code_paths,
    )

    ### ---- Register the model ---- ###
    register_model_info = _register_model(
        model_manager=my_model,
        wrapper_name=wrapper_name,
        run_id=logged_model_info.run_id,
        mlflow_server_kind=mlflow_server_kind,
    )

    return register_model_info



def _log_model(
    model_manager,
    wrapper_name,
    input_example,
    context_artifacts_dict,
    model_name:str = None,
    model_config_path:str = None,
    extra_tags:dict = None,
    local_artifacts_path:str = None,  
    pip_requirements = None,
    extra_pip_requirements = None,  
    code_paths = None,
    infer_code_paths:bool = None  
):
    # Log the model using the defined wrapper in Mlflow
    output = model_manager.wrappers.log_model(
        mlflow_uri=model_manager.mlflow_config['uri'],
        experiment_name=model_manager.experiment.name,
        wrapper_name=wrapper_name,
        input_example=input_example,
        local_artifacts_path=local_artifacts_path,
        model_config_path=model_config_path,
        context_artifacts_dict=context_artifacts_dict,
        extra_tags=extra_tags,
        pip_requirements=pip_requirements,
        extra_pip_requirements=extra_pip_requirements,
        code_paths=code_paths,
        infer_code_paths=infer_code_paths,
        model_name=model_name,
    )
    
    return output



def _register_model(
    run_id,
    wrapper_name,
    model_manager,
    mlflow_server_kind,
):
    model_uri = f"runs:/{run_id}"

    model_manager.register_model(
        model_uri=model_uri,
        wrapper_name=wrapper_name,
    )

    logging.info(f">>> Model successfully registered in MLflow registry with run ID: {run_id}.")

    output = {
        "run_id": run_id,
        "mlcs_env": model_manager.model_config['mlflow_server'][mlflow_server_kind]['env'],
    }

    return output
