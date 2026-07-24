int8_counter = total_counter = 0
def get_counter():
    global int8_counter, total_counter
    return int8_counter, total_counter

def add_counter(int8_inc, total_inc):
    global int8_counter, total_counter
    int8_counter += int8_inc
    total_counter += total_inc