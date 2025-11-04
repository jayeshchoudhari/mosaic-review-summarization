import valohai
import asyncio
import logging
import model_life_cycle_client as mlcs_client
from oidc_python_client.api import OIDCClientWithAutoRefresh
from model_life_cycle_client.models.workflow_type import WorkflowType

from utils.model_lifecycle.services.env_config import (
    get_oidc_config, 
    get_mlcs_endpoint
    )

logging.getLogger().setLevel(logging.INFO)

# Retrieve the Valohai environment kind
vh_env_kind = valohai.parameters("vh_env_kind").value

# Valohai dev environment uses 'sbx' for the model lifecycle service
tamg_mlcs_env = 'sbx' if vh_env_kind == 'dev' else vh_env_kind

# Constants
DEFAULT_ATTEMPTS = None
IMAGE_BUILDING_FINAL_STATUS = "success"
INTERVAL_SECONDS = 90

WORKFLOW_TYPE_MAP = {
    "image_build": WorkflowType.MODEL_IMAGE_BUILDING_WORKFLOW,
    "model_deployment": WorkflowType.MODEL_DEPLOYMENT_WORKFLOW,
}

LOG_MESSAGES = {
    "image_build": {
        "start_check": ">>> Checking status of image build...",
        "success": ">>> Image build finished successfully.",
    },
    "model_deployment": {
        "start_check": ">>> Checking status of model deployment...",
        "success": ">>> Model deployment finished successfully.",
    }
}

logging.getLogger().setLevel(logging.INFO)


def get_workflow_type(check_type: str):
    if check_type not in WORKFLOW_TYPE_MAP:
        raise ValueError(f">>> Unsupported check_type '{check_type}'. Must be one of: {list(WORKFLOW_TYPE_MAP.keys())}")
    return WORKFLOW_TYPE_MAP[check_type]



def get_log_messages(check_type: str):
    return LOG_MESSAGES.get(check_type, {
        "start_check": f">>> Checking status of {check_type}...",
        "success": f">>> {check_type} finished successfully.",
    })



async def fetch_workflow_status(run_id: str, workflow_type):
    config = get_oidc_config()

    oidc_client = OIDCClientWithAutoRefresh(**config)

    token = oidc_client.get_token()
    
    logging.info(">>> OIDC token successfully retrieved")

    endpoint = get_mlcs_endpoint()
    
    configuration = mlcs_client.Configuration(host=endpoint)
    
    kwargs = {
        "header_name": "Authorization",
        "header_value": f"Bearer {token}",
    }

    api_client = mlcs_client.ApiClient(configuration, **kwargs)

    try:
        workflow_status_api = mlcs_client.WorkflowsStatusApi(api_client)
        response = await workflow_status_api.get_workflow_status_v1_workflows_job_id_get(
            run_id, workflow_type
        )
        return response
    finally:
        await api_client.close()



async def check_workflow_status_async(
    run_id: str, 
    check_type: str, 
    max_attempts=None, 
    interval_seconds: int = 90
    ):
    workflow_type = get_workflow_type(check_type)
    messages = get_log_messages(check_type)

    if max_attempts is None:
        unlimited = True
        logging.info(f">>> max_attempts is None. Will check status until it is '{IMAGE_BUILDING_FINAL_STATUS}'.")
    elif isinstance(max_attempts, int) and max_attempts > 0:
        unlimited = False
    else:
        raise ValueError(">>> max_attempts must be a positive integer or None.")

    attempt = 1
    while unlimited or attempt <= max_attempts:
        logging.info(f">>> Attempt {attempt}{'' if unlimited else f' of {max_attempts}'}")
        logging.info(messages["start_check"])

        try:
            response = await fetch_workflow_status(run_id, workflow_type)
            status = response.status.value
            logging.info(f">>> Current status for run ID '{run_id}': {status}")

            if status == IMAGE_BUILDING_FINAL_STATUS:
                logging.info(messages["success"])
                return response
        except Exception as e:
            logging.warning(f">>> Failed to retrieve status on attempt {attempt}: {e}")

        logging.info(f">>> Waiting {interval_seconds} seconds before next attempt...")
        await asyncio.sleep(interval_seconds)
        attempt += 1

    logging.warning(f">>> Max attempts reached. Workflow for run ID '{run_id}' did not finish in expected time.")
    return None



def check_workflow_status(
    run_id: str, 
    check_type: str, 
    max_attempts=DEFAULT_ATTEMPTS,
    interval_seconds: int = INTERVAL_SECONDS
    ):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(
            check_workflow_status_async(
                run_id, 
                check_type, 
                max_attempts,
                interval_seconds
                )
            )
    finally:
        loop.close()
