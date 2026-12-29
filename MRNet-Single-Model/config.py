config = {
    'max_epoch' : 50,
    'log_train' : 100,
    'lr' : 1e-5,
    'starting_epoch' : 0,
    'batch_size' : 1,
    'num_workers' : 0,  # Increase for parallel loading if memory permits.
    'log_val' : 10,
    'task' : 'abnormal', # "meniscus" and  "acl" are the other options
    'weight_decay' : 0.01,
    'patience' : 5,
    'save_model' : 1,
    'exp_name' : 'test'
}