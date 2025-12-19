import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import datasets
import gymnasium as gym
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import math

LEFT, RIGHT = 0, 1
ACTIONS_SPACE = [LEFT, RIGHT]

class FunctionApproximater(nn.Module):
    def __init__(self, input_dim: int, num_actions: int):
        super().__init__()
        self.num_actions = num_actions
        
        self.layer1 = nn.Linear(input_dim, input_dim)
        self.activation1 = nn.ReLU()
        self.layer2 = nn.Linear(input_dim, self.num_actions)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, observation: torch.tensor) -> torch.tensor:
        x = self.layer1(observation)
        x = self.activation1(x)
        x = self.layer2(x)
        return self.softmax(x)

def hidden_layer(W, b):
    return lambda x : np.dot(W, x) + b

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    exps = np.exp(x)
    return exps / np.sum(exps, axis=-1)[:,np.newaxis]

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def binary_cross_entropy_loss(pred, label):
    return -np.sum(label * np.log(pred) + (1 - label) * np.log(1 - pred))

class FunctionApproximatorNumpy:
    def __init__(self, input_dim: int, output_dim: int, learning_rate: float):
        self.W1, self.b1 = np.random.normal(loc=0, scale=1/math.sqrt(input_dim), size=(input_dim, input_dim)), np.random.standard_normal(size=(1,input_dim))
        self.W2, self.b2 = np.random.normal(loc=0, scale=1/math.sqrt(output_dim), size=(input_dim, output_dim)), np.random.standard_normal(size=(1,output_dim))
        self.learning_rate = learning_rate
        self.is_training = False
    
    def forward(self, x: np.array) -> np.array:
        # [N x 4]
        if self.is_training:
            self.x = x
            self.a1 = np.dot(x, self.W1) + self.b1 # [N x input_dim]
            self.h1 = relu(self.a1) 
            self.a2 = np.dot(self.h1, self.W2) + self.b2 # [N x input_dim] x [input_dim x output_dim]
            # print('h2', self.h2)
            self.h2 = sigmoid(self.a2)
            return self.h2
        else:
            x = np.dot(x, self.W1) + self.b1 # [N x input_dim]
            x = relu(x) 
            x = np.dot(x, self.W2) + self.b2 # [N x input_dim] x [input_dim x output_dim]
            return sigmoid(x)

    # d/dy' (-y * log(y') - (1 - y) * log(1-y')) = 
    # - y * (1/y') - (1 - y) * (1 / (1 - y')) = - (y / y') - (1 - y) / (1 - y') =
    #  - y + y * y' - y' + y' * y / (y' * (1 - y')) = 
    # - (y - y') / (y' * (1 - y')) =
    # (y' - y) / (y' * (1 - y'))

    # s(x). s'(x) = (1 - s(x)) * s(x)
    def backward(self, label: np.array, pred: np.array) -> np.array:
        dl_da2 = (pred - label) # [N x 1]

        dl_dW2 = np.transpose(np.dot(dl_da2.T, self.h1)) # [1 x N] x [N x 4] -> 1 x 4 -> 4x2
        dl_db2 = np.sum(dl_da2, axis=0) # [1 x 1]
        dl_dh1 = np.dot(dl_da2, self.W2.T) # [N x 1] x [1 x 4] = [N x 4]

        dl_da1 = dl_dh1 * np.where(self.h1 > 0, 1, 0) # [N x 4]
        dl_dW1 = np.dot(self.x.T, dl_da1) # [4 x N] x [4 x 4] --> 4 x 4
        dl_db1 = np.sum(dl_da1, axis=0) # [1 x 4] --> 4x1


        self.W2 = self.W2 - self.learning_rate * dl_dW2
        self.b2 = self.b2 - self.learning_rate * dl_db2
        self.W1 = self.W1 - self.learning_rate * dl_dW1
        self.b1 = self.b1 - self.learning_rate * dl_db1
    
    def train(self):
        self.is_training = True

    def eval(self):
        self.is_training = False
    

def evaluate(network, env):
    observation, info = env.reset()

    print(f'Starting observation {observation}')

    episode_terminated = False
    total_reward = 0


    while not episode_terminated:
        observation = torch.FloatTensor(observation)
        action = network.forward(observation.numpy())
        if action > 0.5:
            action = RIGHT
        else:
            action = LEFT


        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        episode_terminated = terminated or truncated

    return total_reward


def get_imitation_learning_dataset():
    imitation_learning_dataset = datasets.load_dataset('NathanGavenski/CartPole-v1', split='train')
    observations = []
    actions = []
    for entry in imitation_learning_dataset:
        observations.append(entry['obs'])
        actions.append(entry['actions'])

    observations = torch.FloatTensor(observations)
    actions = torch.FloatTensor(actions).reshape((-1,1))
    
    return TensorDataset(observations, actions)


def train(args):
    dataset = get_imitation_learning_dataset()
    print('Example', dataset[0])
    input_dim = len(dataset[0][0])
    network = FunctionApproximatorNumpy(input_dim, 1, args.learning_rate)
    if args.existing_checkpoint is not None:
        state_dict = torch.load(args.existing_checkpoint)
        network.load_state_dict(state_dict)

    env = gym.make('CartPole-v1', render_mode=None)
    # optimizer = optim.SGD(network.parameters(), lr=args.learning_rate)
    cross_entropy = nn.BCELoss()
    data_loader = DataLoader(dataset, batch_size=50, shuffle=True)

    for epoch in range(1, args.num_epochs+1):
        network.train()
        total_loss = 0
        for observation, action in data_loader:
            # optimizer.zero_grad()
            # print(action)
            output = network.forward(observation.numpy())
            # print(output)
            # print(action.numpy())
            # print(output)
            loss = binary_cross_entropy_loss(output, action.numpy())
            network.backward(action.numpy(), output)
            total_loss += loss
        # print(network.W2)
        # print(network.W1)
        # print(output)
        print(f'Epoch loss: {total_loss / len(dataset)}')


        if epoch % args.evaluation_frequency == 0:
            network.eval()
            reward = evaluate(network, env)
            print(f'Evaluation total reward {reward}')


        if epoch % args.checkpoint_frequency == 0 and args.model_path is not None:
            print('Writing checkpoint...')
            np.save(f'w1_epoch{epoch}.npy', network.W1)
            np.save(f'w2_epoch{epoch}.npy', network.W2)
            np.save(f'b1_epoch{epoch}.npy', network.b1)
            np.save(f'b2_epoch{epoch}.npy', network.b2)
            # path_name = f'{args.model_path}/checkpoint_epoch{epoch}.pt'
            # torch.save(network.state_dict(), path_name)
            print('Checkpoint written.')



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_epochs', type=int, help='Number of epochs.')
    parser.add_argument('--learning_rate', type=float, help='Learning rate to use when training imitation learning model.')
    parser.add_argument('--existing_checkpoint', type=str, help='Existing model checkoint from which to train from.')
    parser.add_argument('--model_path', type=str, help='Path to save model checkpoints.')
    parser.add_argument('--checkpoint_frequency', type=int, help='Frequency at which to save model checkpoints.')
    parser.add_argument('--evaluation_frequency', type=int, help='How frequently to evaluate imitation model by executing on environment.')
    parser.add_argument('--batch_size', type=int, default=100, help='Batch size for learning.')
    parser.add_argument('--evaluate_only', action='store_true')

    args = parser.parse_args()

    if args.evaluate_only:
        assert args.existing_checkpoint is not None and args.existing_checkpoint != '', 'Must supply a checkpoint if evaluating'
        network = FunctionApproximatorNumpy(4, 1, None)
        network.eval()
        network.W1 = np.load('./w1_epoch25.npy')
        network.W2 = np.load('./w2_epoch25.npy')
        network.b1 = np.load('./b1_epoch25.npy')
        network.b2 = np.load('./b2_epoch25.npy')
        # network.load_state_dict(torch.load(args.existing_checkpoint))
        env = gym.make('CartPole-v1', render_mode='human')
        reward = evaluate(network, env)
        print(f'Total reward {reward}')
    else:
        train(args)


if __name__ == '__main__':
    main()