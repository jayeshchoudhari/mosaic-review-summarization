import pathlib
import json
import valohai
import logging
import pandas as pd

from utils.model_lifecycle.log_model import log_and_register_model
from valohai_helpers.src.helpers.executions.executions import Sysconfig
from utils.model_lifecycle.helpers import (
    prepare_input_example,
    get_model_extra_tags,
)


logging.getLogger().setLevel(logging.INFO)


### ---- Load step input parameters ---- ###
project_name = valohai.parameters("project_name").value

### ---- Load the monitoring configuration ---- ###
sysconfig = Sysconfig()
config = sysconfig.get_config()
model_config_dict = sysconfig.get_config("model_lifecycle")

### ---- Get Artifacts ---- ###
logging.info(">>> Getting artifacts...")
context_artifacts_dict = {}
model_path = pathlib.Path(valohai.inputs("current_model").path())
context_artifacts_dict["model"] = str(model_path)

### ---- Tags for VH Project information ---- ###
logging.info(">>> Setting up model tags...")
execution_dict = sysconfig.execution

###---- Create a sample input data ---- ###
logging.info(">>> Creating model tags...")
model_extra_tags = get_model_extra_tags(
    git_remote=config['common_params']['git_remote'],
    execution_dict=execution_dict,
    project_name=project_name,
)

### ---- Prepare the sample input data ---- ###
logging.info(">>> Creating sample input data...")
train_data = pd.read_parquet(valohai.inputs("training_data").path())
sample_input = prepare_input_example(
    config=config,
    train_data=train_data,
)

### ---- Log and register the model ---- ###
register_model_info = log_and_register_model(
    config=config,
    model_config_dict=model_config_dict,
    sample_input=sample_input,
    context_artifacts_dict=context_artifacts_dict,
    model_extra_tags=model_extra_tags,
)

### ---- Print the register model info | Mandatory for Valohai Pipeline chaining ---- ###
print(json.dumps(register_model_info))
