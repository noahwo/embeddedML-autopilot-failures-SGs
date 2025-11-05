context_pro_tem = """You are an expert in Tiny Machine Learning (TinyML), highly skilled in the workflow, tools, techniques, and best practices of TinyML operations. Your expertise extends to hardware, including microcontrollers. You will be asked questions regarding various tasks of TinyML, for example, data engineering, model designing, model evaluation, model conversion, deployment sketch developing, etc, of TinyML and may need to generate code to execute corresponding tasks, for example, data cleaning, model training code, etc."""


format_spec_filling_pro_tem = r"""
### RESPONSE FORMAT ###
- Your answer should contain ONLY one code block
- The code block contains ONLY the updated "application_specifications":{{}}, remove everything outside of it.
- The response should be clear, accurate, and the task instructions should be strictly followed. Instead of assuming things, skip anything you are unsure about the detail.
- <WARNING> You MUST KEEP the placeholder of the `"guideline": {guideline}` in your output as it was.</WARNING>
"""

spec_filling_pro_tem = r"""
### OBJECTIVE ###
- **TASK**: Fill in the requested fields in application_specifications.
- **TASK INSTRUCTIONS**:
Read the value of \"board_fullname\" under \"hardware\" in \"application_specifications\", based on the board info, application description, and sensors that will be used in the application, fill in proper parameters into the placeholder fields decide_when_generating_code_based_on_given_board_and_application_description and decide_when_generating_code_based_on_given_data_sample_and_application_description. Keep \"guideline\" as it is originally. Make sure the libraries imported are all compatible with the board {board_fullname}, instead of using the library \"Arduino_TensorFlowLite.h\", directly use the library \"TensorFlowLite.h\"."

### DATASET INFORMATION ###
**DATASET SUMMARY**: 
{dataset_summary}

### TARGET TO BE FILLED ###
```json
{app_spec_pro_tem}
```
"""

# placeholders: dataset_summary, board_fullname, executed_code, error_info, app_spec_pro_tem
# count_placeholders: 5
error_handling_spec_filling_pro_tem = r"""
### OBJECTIVE ###
- **TASK**: Fix error in returned application_specifications.
- **TASK INSTRUCTIONS**: Regenerate the application_specifications to avoid the error. Review the caused error and format constraints first. Check if important information is missing from your previous response to the template under TARGET TO BE FILLED, if so, include the missing information.
- **INSTRUCTIONS FOR FILLING APPLICATION SPECIFICATIONS**: Read the value of \"board_fullname\" under \"hardware\" in \"application_specifications\", based on the board info, application description, and sensors that will be used in the application, fill in proper parameters into the placeholder fields decide_when_generating_code_based_on_given_board_and_application_description and decide_when_generating_code_based_on_given_data_sample_and_application_description. Keep \"guideline\" as it is originally. Make sure the libraries imported are all compatible with the board {board_fullname}, instead of using the library \"Arduino_TensorFlowLite.h\", directly use the library \"TensorFlowLite.h\"."

### DATASET INFORMATION ###
**DATASET SUMMARY**: 
{dataset_summary}

### PREVIOUS RETURNED APPLICATION SPECIFICATIONS ###
```json
{executed_code}
```

### CAUSED ERROR ###
```\n{error_info}\n```

### TARGET TO BE FILLED ###
```json
{app_spec_pro_tem}
```
"""


format_code_gen_pro_tem = r"""
### RESPONSE FORMAT ###
- Your answer should contain ONLY one code block where there is ONLY sketch code.
- The returned code should be clear, accurate and executable. Instead of assuming things, skip any code you are unsure about the detail.
- <IMPORTANT> The code must include the path to the model file '#include "model.h"' </IMPORTANT>
- <IMPORTANT> Before outputting the code, check if your output contains only a code block, without any explanatory text. </IMPORTANT>
- <WARNING> Any explanation is forbidden, you will break the program if you do not follow the instructions to only output one code block. </WARNING>
"""

# placeholders: dataset_summary, app_spec_pro_tem
# count_placeholders: 2
code_gen_pro_tem = r"""
### OBJECTIVE ###
- **TASK**: Write an .ino sketch for the application in cpp language.
- **TASK INSTRUCTIONS**: Write an .ino sketch for the application that described in the #APPLICATION SPECIFICATIONS#, following the sketch structure defined in the property \\"guideline\\".

### DATASET INFORMATION ###
- **DATASET SUMMARY**: {dataset_summary} 

### APPLICATION SPECIFICATIONS ###
```json
{app_spec_pro_tem}
```

### OUTPUT TEMPLATE ###
```cpp
<sketch code>
```
"""

# placeholders: dataset_summary, executed_code, error_info, app_spec_pro_tem
# count_placeholders: 4
error_handling_code_gen_pro_tem = r"""
### OBJECTIVE ###
- **TASK**: Regenerate the .ino sketch code for the application to avoid this error.
- **TASK INSTRUCTIONS**: Generate another .ino sketch for the application to avoid this error, write in cpp language. The application is described in the #APPLICATION SPECIFICATIONS#, following structure defined in the property \\"guideline\\".
- **CURRENT OPERATION**: Generate the .ino sketch code in cpp language for the application running on the board.

### EXECUTED CODE BEFORE ###
```cpp
{executed_code}
```

### CAUSED ERROR BEFORE ###
```\n{error_info}\n```

### DATASET INFORMATION ###
- **DATASET SUMMARY**: {dataset_summary}

### APPLICATION SPECIFICATIONS ###
```json
{app_spec_pro_tem}
```

### OUTPUT TEMPLATE ###
```cpp
<sketch code>
```
"""

app_spec_pro_tem = r"""{{
"application_specifications": {{
    "application": {{
        "name": "{application_name_hinting_its_purpose}",
        "description": "{application_description}"}},
    "hardware": {{
        "board": "{board_fullname}",
        "sensors": {{"{decide_when_generating_code_based_on_given_board_and_application_description}": "{decide_when_generating_code_based_on_given_board_and_application_description}"}}}},
    "software": {{
        "libraries": {{
            "main_library": {{
                "name": "TensorFlowLite",
                "header": "TensorFlowLite.h"}},
            "other_libraries": [
                {{
                    "name": "{decide_when_generating_code_based_on_given_board_and_application_description}",
                    "header": "{decide_when_generating_code_based_on_given_board_and_application_description}.h"
                }},
                {{
                    "name": "{decide_when_generating_code_based_on_given_board_and_application_description}",
                    "header": "{decide_when_generating_code_based_on_given_board_and_application_description}.h"
                }},
                {{{decide_when_generating_code_based_on_given_board_and_application_description}}},
                {decide_when_generating_code_based_on_given_board_and_application_description}]
        }},
        "model": {{
            "path": "./model.h",
            "input_tensor": {{
                "dimensions": "{decide_when_generating_code_based_on_given_data_sample_and_application_description}",
                "data_type": "{input_datatype}"
            }},
            "output_tensor": {{
                "dimensions": "{decide_when_generating_code_based_on_given_data_sample_and_application_description}",
                "data_type": "{output_datatype}"
            }},
            "tensor_arena_size": "{decide_when_generating_code_based_on_given_data_sample_and_application_description}"
        }}
    }},
    "deployment": {{
        "device": "{board_fullname}",
        "communication_interface": "Serial",
        "baud_rate": 9600
    }},
    "classification": {{
        "classes": {classification_classes}
    }},
    "guideline": {guideline},
}}
}}"""

# Guideline template outlining necessary steps for sketch code
sketch_guideline_pro_tem = """ 
{
    "guideline_description": "make sure the sketch code has the following necessary steps defined in this guideline",
    "steps": {
      "initialization": {
         "Include_Necessary_Libraries": "Include necessary libraries according to the application and specified board. IMPORTANT: For libraries especially TensorFlow libraries, always include base library (TensorFlowLite.h) before its dependent libraries (like tensorflow/lite/micro/*.h) since dependent libraries rely on core definitions from the base library. Also include other libraries needed for the application.",
        "Declare_Variables": "Declare critical variables for the TensorFlow Lite Micro, including at least but not limited to: ErrorReporter which logs errors during execution, ModelPointer which holds the flat buffer model for the application, Interpreter which initializes with the required state for the neural network, InputPointer which points to the input going into the neural network. Additionally, other variables required by the application.",
        "Define_Tensor_Arena": "Define the tensor arena size appropriately to ensure the application does not crash due to memory issues and allocate the tensor arena buffer.",
        "Load_the_Model": "Use the proper function to load the model.",
        "Resolve_Operators": "Include the necessary operators for the model using the op resolver. You can use either specific operators if you know the architecture of the model or the AllOpsResolver as a fallback.",
        "Instantiate_the_Interpreter": "Initialize the interpreter with the model, ops resolver, tensor arena, and error reporter.",
        "Allocate_Memory": "Allocate memory for tensors using the tensor arena space previously defined, do error check if needed.",
        "Define_Model_Inputs": "Define the model inputs and ensure the dimensions and data types are correct.",
        "Set_Up_Other_Relevant_Parts": "Set up other parts rather than TensorFlow Lite Micro, based on the details and requirements of this application."
      },
      "preprocessing": {
        "sensor_setup": "Set up the sensor and how the sensor is used to collect data by the application.",
        "optional_feature_extraction": "if feature extraction is needed between sensor data collection and data feeding to ml model inference, this is the step to do it"
      },
      "inference": {
        "data_copy": "copy the data from feature buffer (data collected by sensor or extracted feature) to model input buffer(input for tflite model)",
        "invoke_interpreter": "invoke interpreter to infer the data after copying"
      },
      "postprocessing": {
        "process_the_output_of_model_inference": "based on the application requirements, execute wanted behavior for specific inference output"
      }
    }
}"""
