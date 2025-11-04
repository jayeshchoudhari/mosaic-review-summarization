import valohai
import asyncio
import logging
import model_life_cycle_client as mlcs_client
from oidc_python_client.api import OIDCClientWithAutoRefresh

from utils.model_lifecycle.services.env_config import (
    get_oidc_config, 
    get_mlcs_endpoint
    )

logging.getLogger().setLevel(logging.INFO)

# Retrieve the Valohai environment kind
vh_env_kind = valohai.parameters("vh_env_kind").value

# Valohai dev environment uses 'sbx' for the model lifecycle service
tamg_mlcs_env = 'sbx' if vh_env_kind == 'dev' else vh_env_kind


async def trigger_image_build(run_id: str):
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
    image_build_api = mlcs_client.ModelImageBuildApi(api_client)

    # Async call — must be awaited
    image_build_response = await image_build_api.image_build_v1_build_models_model_id_image_post(run_id)
    return image_build_response

def run_trigger_image_build(run_id: str):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        response = loop.run_until_complete(trigger_image_build(run_id))
        logging.info(">>> Image build triggered successfully.")
        return response
    finally:
        loop.close()