import numpy as np
from ann import MultiLayerPerceptron, f_relu, f_sigmoid
from mnist import load_data


def label_to_bit_vector(labels, nbits):
    bit_vector = np.zeros((labels.shape[0], nbits))
    for i in range(labels.shape[0]):
        bit_vector[i, labels[i]] = 1.0

    return bit_vector

def create_batches(data, labels, batch_size, create_bit_vector=False):
    N = data.shape[0]
    print ("Batch size {0}, the number of examples {1}.".format(batch_size,N))

    if N % batch_size != 0:
        print ("Warning in create_minibatches(): Batch size {0} does not " \
              "evenly divide the number of examples {1}.".format(batch_size,N))
    chunked_data = []
    chunked_labels = []
    idx = 0
    while idx + batch_size <= N:
        chunked_data.append(data[idx:idx+batch_size, :])
        if not create_bit_vector:
            chunked_labels.append(labels[idx:idx+batch_size])
        else:
            bit_vector = label_to_bit_vector(labels[idx:idx+batch_size], 10)
            chunked_labels.append(bit_vector)

        idx += batch_size

    return chunked_data, chunked_labels

def prepare_for_backprop(batch_size, Train_images, Train_labels, Valid_images, Valid_labels):
    
    print ("Creating data...")
    batched_train_data, batched_train_labels = create_batches(Train_images, Train_labels,
                                              batch_size,
                                              create_bit_vector=True)
    batched_valid_data, batched_valid_labels = create_batches(Valid_images, Valid_labels,
                                              batch_size,
                                              create_bit_vector=True)
    print ("Done!")


    return batched_train_data, batched_train_labels,  batched_valid_data, batched_valid_labels

def run_pipeline(batch_size=100, lr=0.05, activation=f_sigmoid):
    print(f"Running - lr={lr} - activation = {"sigmoid" if activation is f_sigmoid else "relu"}")

    batch_size = 100

    (Xtr, Ltr), (X_test, L_test) = load_data()

    train_data, train_labels, valid_data, valid_labels=prepare_for_backprop(batch_size, Xtr, Ltr, X_test, L_test)

    mlp = MultiLayerPerceptron(layer_config=[784, 100, 100, 10], batch_size=batch_size, act_function=activation)

    mlp.evaluate(train_data, train_labels, valid_data, valid_labels,
                eval_train=True, eta=lr)

    print("Done:)\n\n")

def lr_pipeline():
    for lr in [0.5, 0.05, 0.005]:
        run_pipeline(lr=lr)

def relu():
    for lr in [0.5, 0.05, 0.005, 0.0005]:
        run_pipeline(lr=lr, activation=f_relu)

def main():
    # lr_pipeline()
    relu()

if __name__ == "__main__":
    main()