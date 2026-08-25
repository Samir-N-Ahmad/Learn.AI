from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM
from transformers import AutoTokenizer
from transformers import GenerationConfig


huggingface_dataset_name = "knkarthick/dialogsum"


dash_line = '-'.join('' for x in range(100))
try:
    dataset = load_dataset(huggingface_dataset_name,  split="train")
    example_indices = [40, 200]
    print("dataset loaded..")

    for i, index in enumerate(example_indices):
        print(dash_line)
        print('Example ', i + 1)
        print(dash_line)
        print('INPUT DIALOGUE:')
        print(dataset[index]['dialogue'])
        print(dash_line)
        print('BASELINE HUMAN SUMMARY:')
        print(dataset[index]['summary'])
        print(dash_line)
        print()
except Exception as e:
    print(f"An error happened {e}")
    
model_name='google/flan-t5-base'

print(f'Loading model {model_name}')

try:
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    sentence = "What time is it, Tom?"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    sentence_encoded = tokenizer(sentence, return_tensors='pt')

    sentence_decoded = tokenizer.decode(
            sentence_encoded["input_ids"][0], 
            skip_special_tokens=True
        )
    print('ENCODED SENTENCE:')
    print(sentence_encoded["input_ids"][0])
    print('\nDECODED SENTENCE:')
    print(sentence_decoded)
    
    
    print(dash_line)
    print(dash_line)
    print("Sumaizing with 0 shot")
    print(dash_line)
    print(dash_line)
    dialogue = dataset[index]['dialogue']
    summary = dataset[index]['summary']
    
    inputs = tokenizer(dialogue, return_tensors='pt')
    output = tokenizer.decode(
        model.generate(
            inputs["input_ids"], 
            max_new_tokens=50,
        )[0], 
        skip_special_tokens=True
    )
    print(dash_line)
    print('Example ', i + 1)
    print(dash_line)
    print(f'INPUT PROMPT:\n{dialogue}')
    print(dash_line)
    print(f'BASELINE HUMAN SUMMARY:\n{summary}')
    print(dash_line)
    print(f'MODEL GENERATION - WITHOUT PROMPT ENGINEERING:\n{output}\n')
except Exception as e:
    print(f'Faild to load model with error {e}')



