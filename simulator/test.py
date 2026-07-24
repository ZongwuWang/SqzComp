
import os

import pandas


def lookup_pandas_dataframe(data, lookup_dict):
    '''
    Lookup a pandas dataframe using a key-value dict
    '''
    data = data.drop_duplicates()
    for key in lookup_dict:
        data = data.loc[data[key] == lookup_dict[key]]
        # print(f'key: {key}, value: {lookup_dict[key]}, data: {data[key]}')
    return data

core_csv = os.path.join('./results', 'systolic_array_synth.csv')
core_synth_data = pandas.read_csv(core_csv)
module_column = 'Module' if 'Module' in core_synth_data.columns else 'hw'

lookup_dict = {}

core_data = lookup_pandas_dataframe(core_synth_data, lookup_dict)

hw = 'mant'
lookup_dict[module_column] = hw
core_data = lookup_pandas_dataframe(core_synth_data, lookup_dict)
assert len(core_data) == 1

print(core_data['Leakage Power (nW)'].iloc[0], core_data['Dynamic Power (nW)'].iloc[0])
