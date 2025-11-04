import json
import yaml
import logging
import traceback
import valohai
import pandas as pd

from monitoring_helpers.reports.report import Report 
from valohai_helpers.src.helpers.executions.executions import Sysconfig
from valohai_helpers.src.helpers.executions.executions import create_alias

logging.getLogger().setLevel(logging.INFO)

# Load the system configuration object
sysconfig = Sysconfig()


def monitor_data(
    has_report_upload: bool=False,
    apply_default_report: bool=False,
    target_dataset: str=None,
) -> str:
    """
    Monitor the data and generate the report
    """    
    try:
        # Load the monitoring configuration
        monitor_config = sysconfig.get_config("monitoring")
        
        # Load Column Mapping from the monitoring configuration
        column_mapping = monitor_config['column_mapping']['dataset'].get(target_dataset, None)

        # Load the current data
        current_data = pd.read_parquet(valohai.inputs(target_dataset).path())

        # Load the custom report if available for the <target_dataset>. If not, set it to None
        if  monitor_config.get('report_list', None) is not None and \
            monitor_config['report_list']['dataset'].get(target_dataset, None) is not None:
            
            custom_report = monitor_config['report_list']['dataset'][target_dataset]
        else:
            custom_report = None

        # Create a report object
        report = Report(
            current_data=current_data, 
            custom_report=custom_report,
            column_mapping=column_mapping,
            apply_default_report=apply_default_report,
            data_sample=monitor_config['base_config']['data_sample'],
        ) 

        # Generate the reports
        report.run()

        # Upload the reports if the parameter is set to True
        if has_report_upload:

            # Export the reports
            report.export()
            
            # Load resource ulopad parameter
            upload_resource = valohai.parameters("upload_resource").value

            # Retrieve the project name from the system configuration. eg. "Valohai/my-ml-project"
            project_name = sysconfig.execution['valohai.project-name']

            # Define the upload parameters
            upload_params = monitor_config['upload_params'][upload_resource]

            # Add the project name to the key - this is mandatory since the bucket is shared between ML projects
            upload_params['key'] = f"{upload_params['key']}/{project_name}"

            # Upload the reports
            report.upload(
                resource = upload_resource,
                upload_params = upload_params,
            )

        # Define the monitor report path dictionary
        monitor_report_path = {
            "default_data_drift_reports": None,
            "default_data_quality_reports": None,
            "custom_reports": None,
        }

        if apply_default_report:            
            # Define the default report aliases
            data_drift_report_alias = f"{target_dataset}_default_data_drift_reports"
            data_quality_report_alias = f"{target_dataset}_default_data_quality_reports"   

            ## JSON Report Generation
            # Save the default data drift reports to a JSON file and upload it to Valohai
            save_path_default_data_drift_reports = valohai.outputs().path(f"{data_drift_report_alias}.json")
            report.report_operator['default_data_drift_reports'].save_json(save_path_default_data_drift_reports)
            create_alias(save_path_default_data_drift_reports, data_drift_report_alias)

            # Save the default data quality reports to a JSON file and upload it to Valohai
            save_path_default_data_quality_reports = valohai.outputs().path(f"{data_quality_report_alias}.json")
            report.report_operator['default_data_quality_reports'].save_json(save_path_default_data_quality_reports)
            create_alias(save_path_default_data_quality_reports, data_quality_report_alias)

            ## HTML Report Generation
            # Save the default data drift reports to a HTML file and upload it to Valohai
            save_path_default_data_drift_reports_html = valohai.outputs().path(f"{data_drift_report_alias}.html")
            report.report_operator['default_data_drift_reports'].save_html(save_path_default_data_drift_reports_html)
            create_alias(save_path_default_data_drift_reports_html, f"{data_drift_report_alias}_html")

            # Save the default data quality reports to a JSON file and upload it to Valohai
            save_path_default_data_quality_reports_html = valohai.outputs().path(f"{data_quality_report_alias}.html")
            report.report_operator['default_data_quality_reports'].save_html(save_path_default_data_quality_reports_html)
            create_alias(save_path_default_data_quality_reports_html, f"{data_quality_report_alias}_html")


            # Add the report paths to the output report path dictionary
            monitor_report_path["default_data_drift_reports"] = save_path_default_data_drift_reports
            monitor_report_path["default_data_quality_reports"] = save_path_default_data_quality_reports
        
        if custom_report is not None:            
            # Define the custom report alias
            custom_report_alias = f"{target_dataset}_custom_reports"

            # Save the custom reports to a JSON file and upload it to Valohai
            save_path_custom_reports = valohai.outputs().path(f"{custom_report_alias}.json")
            report.report_operator['custom_reports'].save_json(save_path_custom_reports)
            create_alias(save_path_custom_reports, custom_report_alias)

            # Save the custom reports to a HTML file and upload it to Valohai
            save_path_custom_reports_html = valohai.outputs().path(f"{custom_report_alias}.html")
            report.report_operator['custom_reports'].save_html(save_path_custom_reports_html)
            create_alias(save_path_custom_reports_html, f"{custom_report_alias}_html")

            # Add the report paths to the output report path dictionary
            monitor_report_path["custom_reports"] = save_path_custom_reports

        return monitor_report_path


    except Exception as e:
        logging.getLogger().setLevel(logging.ERROR)
        logging.error(f">>> [{target_dataset}] An unexpected error occurred during 'utils.monitoring.monitor_data()' execution")
        logging.error(traceback.format_exc())
        raise e



def check_monitor_report(
    monitor_report_path: str,
    target_dataset: str,
    ) -> bool:
    """
    Check the monitor report
    """
    try:

        # Load the monitoring configuration
        monitor_config = sysconfig.get_config("monitoring")
        monitor_check = monitor_config.get('check_report_rules', None)
        
        # Check if monitor check structure is defined. 
        if monitor_check is None:
            logging.warning(
                """
                >>> There is no monitor check rules defined in the monitoring configuration
                >>> Please define the 'check_report_rules' key in your configs/monitoring/config.yaml file
                """
                )
            return True
        # Check if monitor check is enabled - If not, skip the monitor check
        if monitor_check['run_monitor_check'] is False:
            logging.info(f">>> [{target_dataset}] Monitor check is disabled. No monitor check will be performed")
            return True
        
        # Initialize the monitor result structure
        monitor_result = {}

        # Load the monitor reports - Default data drift report
        if monitor_report_path['default_data_drift_reports'] is not None:
            logging.info(f">>> [{target_dataset}] Loading default data drift reports")
            with open(monitor_report_path['default_data_drift_reports']) as json_file:
                monitor_result['default_data_drift_reports'] = json.load(json_file)

        # Load the monitor reports - Default data quality report
        if monitor_report_path['default_data_quality_reports'] is not None:
            logging.info(f">>> [{target_dataset}] Loading default data quality reports")
            with open(monitor_report_path['default_data_quality_reports']) as json_file:
                monitor_result['default_data_quality_reports'] = json.load(json_file)

        # Load the monitor reports - Custom reports
        if monitor_report_path['custom_reports'] is not None:
            logging.info(f">>> [{target_dataset}] Loading custom reports")
            with open(monitor_report_path['custom_reports']) as json_file:
                monitor_result['custom_reports'] = json.load(json_file)


        ### Initialize the report validation structure
        report_validation = {}

        # Add the validation rules to the report validation structure - To keep track of the validation rules
        report_validation['validation_rules'] = {
            'run_monitor_check': monitor_check['run_monitor_check'],
            'final_validation': monitor_check['final_validation'],
        }

        # Add a substructure to store aggregated results
        report_validation['final_result'] = {'all': None,'any': None}

        # Initialize the report final result list - will be used to check the final validation
        report_final_result = []

        ### Check the monitor report
        for report_group in ['default_data_drift_reports', 'default_data_quality_reports', 'custom_reports']:
            has_report_group = monitor_result.get(report_group, False)
            
            if has_report_group:
                for report in monitor_result[report_group]['metrics']:
                    if report['metric'] in list(monitor_check['dataset'][target_dataset]['report'].keys()):

                        # Extract the report name and result from the monitor report
                        report_name = report['metric']

                        # Extract the report result structure
                        report_result = report['result']

                        # Add the report name to the report validation structure
                        report_validation[report_name] = {'validations': {}}
                                                
                        # Extract the validations for the report check configuration
                        validations = list(monitor_check['dataset'][target_dataset]['report'][report_name].get('validations', None))
                        
                        logging.info(f">>> [{target_dataset}] Monitoring check - {report_group} | {report_name}")

                        # Iterate over the validation list
                        for val in validations:
                            
                            # If a Report does not have a validation structure defined in check_report_rules structure, skip the check
                            if val is None:
                                logging.warning(f"""
                                >>> No validation structure defined for the monitor check report: {report_name}
                                >>> Report check for this report will be skipped.
                                """)

                            # Add the validation to the report validation structure
                            report_validation[report_name]['validations'][val] = {}

                            # Iterate over the validation structure from the check_report_rules structure
                            for val_field, val_rule in monitor_check['dataset'][target_dataset]['report'][report_name]['validations'][val].items():
                                
                                report_validation[report_name]['validations'][val].update({val_field: {}})
                                
                                logging.info(f">>> [{target_dataset}] Monitoring check - {val} ({val_field}: {val_rule})")

                                # Create a substructure to store the validation rule content
                                val_rule_content = {}

                                # Extract the result value based on the validation rule source - Rule condition is applied to current dataset
                                if isinstance(val_rule, dict) and 'current' in list(val_rule.keys()):
                                    val_rule_content['current'] = val_rule['current']
                                    result_value = report_result['current'][val_field]
                                
                                # Extract the result value based on the validation rule source - Rule condition is applied to reference dataset
                                if isinstance(val_rule, dict) and 'reference' in list(val_rule.keys()):
                                    val_rule_content['reference'] = val_rule['reference']
                                    result_value = report_result['reference'][val_field]
                                
                                # Extract the result value - No distinction between current and reference dataset
                                if not isinstance(val_rule, dict):
                                    val_rule_content['consolidated'] = val_rule
                                    result_value = report_result[val_field]

                                # Iterate over the validation rule content. eg. current, reference, consolidated(no distinction between current and reference)
                                for val_rule_source in list(val_rule_content.keys()):

                                    # Extract the validation rule condition
                                    val_rule_condition = val_rule_content[val_rule_source]

                                    # Check the validation rule condition based on the validation type - Boolean
                                    if val == 'boolean':
                                        check_result = result_value == val_rule_condition
                                        report_final_result.append(check_result)

                                        # Add the validation result to the report validation structure
                                        report_validation[report_name]['validations'][val][val_field] = {
                                            'expected_result': val_rule_condition,
                                            'actual_result': result_value,
                                            'test_passed': check_result,
                                            'dataset_check': val_rule_source,
                                        }

                                    # Check the validation rule condition based on the validation type - Range
                                    elif val == 'range':

                                        # Check if the validation rule condition is a dictionary and iterate over the fields
                                        if isinstance(val_rule_condition, dict):

                                            for field, check in val_rule_condition.items():

                                                # Add the field substructure to the report validation structure
                                                report_validation[report_name]['validations'][val][val_field].update({field: {}})
                                                
                                                # Check the validation rule condition
                                                check_result = check[0] <= result_value[field] <= check[1]

                                                # Add the validation result to the report validation structure
                                                report_final_result.append(check_result)

                                                # Add the validation result to the report validation structure
                                                field_result_ouput = {
                                                    'expected_range': str(check),
                                                    'actual_result': result_value[field],
                                                    'test_passed': check_result,
                                                    'dataset_split': val_rule_source,
                                                }

                                                # Add the field result to the report validation structure
                                                report_validation[report_name]['validations'][val][val_field][field] = field_result_ouput
                                                
                                        else:
                                            # Check the validation rule condition
                                            check_result = val_rule_condition[0] <= result_value <= val_rule_condition[1]

                                            # Add the validation result to the report validation structure
                                            report_final_result.append(check_result)

                                            # Add the validation result to the report validation structure
                                            report_validation[report_name]['validations'][val][val_field] = {
                                                'expected_range': str(val_rule_condition),
                                                'actual_result': result_value,
                                                'test_passed': check_result,
                                                'dataset_split': val_rule_source,
                                            }

        # Add the final result to the report validation structure
        report_validation['final_result']['all'] = all(report_final_result)
        report_validation['final_result']['any'] = any(report_final_result)

        report_validation['final_result']['total_checks'] = {
            'total_checks': len(report_final_result),
            'total_passed': sum(report_final_result),
            'total_failed': len(report_final_result) - sum(report_final_result),
        }
        
        ### Save monitor check results as Valohai output yaml file
        save_path_monitor_check_results = valohai.outputs().path(f"{target_dataset}_monitor_check_results.yaml")
        with open(save_path_monitor_check_results, 'w+') as f:
            yaml.dump(report_validation, f)
        # Create an alias for the monitor check results file
        create_alias(save_path_monitor_check_results, f"{target_dataset}_monitor_check_results")

        ### Save monitor check parameters as Valohai output yaml file - To keep track of parameters and configurations
        save_path_monitor_check_configuration = valohai.outputs().path(f"{target_dataset}_monitor_check_configuration.yaml")
        with open(save_path_monitor_check_configuration, 'w+') as f:
            yaml.dump(monitor_check, f)
        # Create an alias for the monitor check configuration file
        create_alias(save_path_monitor_check_configuration, f"{target_dataset}_monitor_check_configuration")

        # Check the final validation
        if monitor_check['run_monitor_check']:
            
            if report_validation['final_result'][monitor_check['final_validation']]:
                logging.info(f">>> [{target_dataset}] Monitor report validation passed successfully")
                return True
            
            else:
                logging.error(f">>> [{target_dataset}] Monitor report validation failed. Please check execution output files for more details")
                return False
        
        else:
            logging.info(f">>> [{target_dataset}] run_monitor_check set to False. No monitor check will be performed.")
            return True

    except Exception as e:
        logging.getLogger().setLevel(logging.ERROR)
        logging.error(f">>> [{target_dataset}] An unexpected error occurred during 'utils.monitoring.check_monitor_report()' execution")
        logging.error(traceback.format_exc())
        raise e
