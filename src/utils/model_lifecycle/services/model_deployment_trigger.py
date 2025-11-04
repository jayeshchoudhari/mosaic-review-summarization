import asyncio
import logging
import model_life_cycle_client as mlcs_client
from oidc_python_client.api import OIDCClientWithAutoRefresh

from model_life_cycle_client.models import (
    InferenceGraph, 
    ModelDeploymentRequest, 
    ModelDeploymentSpec, 
    InferenceGraphNode,
    )

from utils.model_lifecycle.services.env_config import (
    get_oidc_config, 
    get_mlcs_endpoint,
    get_deployment_env,
    )

logging.getLogger().setLevel(logging.INFO)

async def trigger_deployment(
    run_id:str=None,
    deploy_project:str=None,
    deploy_namespace:str=None,
    deployment_name:str=None,
    ):

    inference_graph_env = get_deployment_env()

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
    model_deployment_api = mlcs_client.ModelDeploymentApi(api_client)

    try: 
        logging.info(">>> Triggering model deployment...")

        model_node = InferenceGraphNode(name=deployment_name,run_id=run_id, node_type="model")
        ig = InferenceGraph(nodes=[model_node],edges={deployment_name: []})

        request = ModelDeploymentRequest(
            deploy_project=deploy_project,
            deploy_namespace=deploy_namespace,
            deploy_spec=ModelDeploymentSpec(
                graph=ig
            ),
        )

        model_deployment_response = await model_deployment_api.model_deployment_v1_deploy_models_model_id_env_post(
            deployment_name, 
            inference_graph_env, 
            request
        )
    
        logging.info(">>> Model deployment triggered successfully.")
        logging.info(f">>> Deployment response: {model_deployment_response}")
        return model_deployment_response
    
    
    except Exception as e:
        logging.error(f">>> API call failed: {e}")
        raise
    finally:
        await api_client.close()


def run_deployment_trigger(
    run_id:str=None,
    deploy_project:str=None,
    deploy_namespace:str=None,
    deployment_name:str=None,
    ):
    try:

        logging.info(">>> Starting deployment trigger...")
        logging.info(f">>> Arguments: run_id={run_id}")
        logging.info(f">>> Arguments: deploy_project={deploy_project}")
        logging.info(f">>> Arguments: deploy_namespace={deploy_namespace}")
        logging.info(f">>> Arguments: deployment_name={deployment_name}")
        
        # Ensure all arguments are provided
        assert all(arg is not None for arg in [run_id, deploy_project, deploy_namespace, deployment_name]), \
        "All arguments to `run_deployment_trigger()` must be provided and not None"


        return asyncio.run(trigger_deployment(
            run_id,
            deploy_project,
            deploy_namespace,
            deployment_name,
            ))
    except Exception as e:
        # fallback for environments where asyncio.run is not suitable (e.g., Jupyter)
        logging.warning(f">>> Runtime warning: {e}. Falling back to manual event loop.")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(trigger_deployment(run_id))
        finally:
            loop.close()
