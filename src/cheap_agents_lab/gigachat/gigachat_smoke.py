import os
from pathlib import Path

from gigachat import GigaChat

payload = {
    'messages': [
        {
            'role': 'user',
            'content': 'How many singers do we have? Call get_schema before writing SQL. Return only SQL.',
        },
    ],
    'functions': [
        {
            'name': 'get_schema',
            'description': 'Returns the database tables and columns.',
            'parameters': {'type': 'object', 'properties': {}},
        },
    ],
    'function_call': 'auto',
}

with GigaChat(
    credentials=os.environ['GIGACHAT_AUTH_KEY'],
    scope='GIGACHAT_API_PERS',
    ca_bundle_file='/Users/dmitry/cheap-agents-lab/russian_trusted_root_ca_pem.crt',
    model='GigaChat-3-Ultra',
) as giga:
    response = giga.chat(payload=payload)
    print(response.choices[0].message.content)
    print(response.choices[0].message.function_call)