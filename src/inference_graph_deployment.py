import valohai
import logging
import traceback

from utils.model_lifecycle.services.model_deployment_trigger import run_deployment_trigger


logging.getLogger().setLevel(logging.INFO)

try:
    run_id = valohai.parameters("run_id").value
    deploy_project = valohai.parameters("deploy_project").value
    deploy_namespace = valohai.parameters("deploy_namespace").value
    deployment_name = valohai.parameters("deployment_name").value

    response_deployment = run_deployment_trigger(
        run_id,
        deploy_project,
        deploy_namespace,
        deployment_name,
        )
    
   
    

except Exception as e:
    logging.error(">>> An error occurred during the image build process:")
    logging.error(traceback.format_exc())
    raise e