import os
import valohai
import logging
import traceback

from utils.monitoring import (
    monitor_data, 
    check_monitor_report,
    )

from utils.auth import init_secrets

logging.getLogger().setLevel(logging.INFO)

# Initialize secrets
init_secrets()

logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")


try:
    # Load step parameters
    has_report_upload = valohai.parameters("has_report_upload").value
    apply_default_report = valohai.parameters("apply_default_report").value
    failed_check_must_stop_pipeline = valohai.parameters("failed_check_must_stop_pipeline").value
    target_dataset = valohai.parameters("target_dataset").value

    # Monitor data
    #  - generate the report
    #  - upload the report if the parameter 'has_report_upload' is set to True 
    #  - return the path to the report file
    monitor_report_path = monitor_data(
        has_report_upload=has_report_upload,
        apply_default_report=apply_default_report,
        target_dataset=target_dataset,
    )

    # Check report results
    # return True if the monitoring check passed, False otherwise
    monitor_result = check_monitor_report(
        monitor_report_path = monitor_report_path,
        target_dataset=target_dataset,
        )


    # Stop the pipeline if the monitoring check failed 
    if failed_check_must_stop_pipeline and not monitor_result:
        raise ValueError(f">>> [{target_dataset}] The monitoring check failed. The pipeline will be stopped.")


except Exception as e:
    logging.getLogger().setLevel(logging.ERROR)
    logging.error(f">>> [{target_dataset}] An unexpected error occurred during execution")
    logging.error(traceback.format_exc())
    raise e
