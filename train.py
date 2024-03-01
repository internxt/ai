
def train_model(model_name, ref_dirname, scaled_dirname, low_res_dirname):
    # Prepare dataset
    filenames = nn_utils.load_filenames(ref_dirname, scaled_dirname, low_res_dirname)
    dataset = nn_utils.create_dataset(filenames)
    iterator = dataset.make_initializable_iterator()
    reference, scaled_img, low_res_img, ref_name, scaled_name, low_res_name = iterator.get_next()

    # Start model
    r = model_name.scaler_conv_net(low_res_img, scaled_img, False)
    mse = tf.reduce_mean(tf.square(r - reference))

    # Error: optimizer not defined yet


    # Continue with optimizer
    optimizer = tf.train.AdamOptimizer(learning_rate=0.001)
    training_op = optimizer.minimize(mse)

    # Error: missing session initialization call
    with tf.Session() as sess:
        init = tf.global_variables_initializer()
        sess.run(init)

