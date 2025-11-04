#import os
#import asyncio

import logging
import valohai
import traceback
import time
import json

from utils.model_lifecycle.services.workflow_status import check_workflow_status
from utils.model_lifecycle.services.image_build_trigger import run_trigger_image_build

logging.getLogger().setLevel(logging.INFO)

try:
    run_id = valohai.parameters("run_id").value
    mlcs_env = valohai.parameters("mlcs_env").value

    response_trigger = run_trigger_image_build(run_id)

    time.sleep(30)

    response_status = check_workflow_status(run_id, check_type="image_build")
    
    print(json.dumps({
        "run_id": run_id,
        "mlcs_env": mlcs_env,
        }))

except Exception as e:
    logging.error(">>> An error occurred during the image build process:")
    logging.error(traceback.format_exc())
    raise e
