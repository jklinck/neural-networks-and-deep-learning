import network
import network2
import mnist_loader 

training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
training_data_raw, validation_data_raw, test_data_raw = mnist_loader.load_data()

# uses network.py
net = network.Network([784, 30, 10])
net.SGD(training_data, 30, 10, 3.0, test_data=test_data)

# uses network2.py
# net = network2.Network([784, 30, 10])
# net.SGD(training_data, 30, 10, 3.0,
#         evaluation_data=test_data,
#         monitor_evaluation_accuracy=True)

# uses network4.py
# net = network.Network([784, 30, 10])

if __name__ == "__main__":
    print("Success!!!!!!!!!!!!!!!")