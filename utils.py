import yaml

def yaml_parser(config_path='config.yaml'):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    input_dim = config.get('input_dim', 13)
    num_classes = config.get('num_classes', 2)
    num_heads = config.get('num_heads', 8)
    num_layers = config.get('num_layers', 8)
    dim_feedforward = config.get('dim_feedforward', 1024)
    batch_size = config.get('batch_size', 32)
    pkl_file_path = config.get('pkl_file_path', 'data.pkl')
    num_devices = config.get('num_devices', 11)
    test_size = config.get('test_size', 0.2)
    num_epochs = config.get('num_epochs', 10)
    random_state = config.get('random_state', 42)
    lr = config.get('lr', 0.001)
    
    return (
        input_dim, num_classes, num_heads, num_layers, dim_feedforward,
        batch_size, pkl_file_path, num_devices, test_size, num_epochs, random_state, lr
    )
