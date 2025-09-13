import numpy as np
import torch
import transformers
import torch.nn as nn #neural networks sublib
from models.trajectory_model import TrajectoryModel
from Decision_Transformer.gym.decision_transformer.models.trajectory_gpt2 import GPT2Model

#Raw data into embedded one dimensions
#states: (batch_size, seq_length, 5) → (batch_size, seq_length, hidden_size)
#actions: (batch_size, seq_length, 3) → (batch_size, seq_length, hidden_size)
#returns: (batch_size, seq_length, 1) → (batch_size, seq_length, hidden_size)
#timesteps: (batch_size, seq_length) → (batch_size, seq_length, hidden_size)

class DecisionTransformer(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            max_length=256,
            max_ep_length=24*60,
            action_tanh=True, #useful when u want actions in between 1 and -1 consider not norming in ur data generation
            # whether to squash the output actions using a tanh
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            **kwargs # catch-all for extra arguments (if needed)
            
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)
        #state_dim, act_dim are passed to the parent
        self.hidden_size = hidden_size #is in this child class not passed there
        # ⚠️ We manually handle positions, so vocab_size doesn't matter
        config = transformers.GPT2Config(
            vocab_size=1,  # dummy value, we don't use tokens
            n_embd=hidden_size,
            n_head=1,
            n_layer=3,
            #  device = torch.device( "cuda"),
            **kwargs
        )

        # 🧠 Create GPT2Model and remove its positional embeddings
        self.transformer = GPT2Model(config)


        # 🧱 Custom embedding layers
        self.embed_timestep = nn.Embedding(max_ep_length, hidden_size)
        self.embed_return = nn.Linear(1, hidden_size)
        self.embed_state = nn.Linear(state_dim, hidden_size)
        self.embed_action = nn.Linear(act_dim, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # 🔮 Prediction heads
        self.predict_state = nn.Linear(hidden_size, state_dim)
        self.predict_action = nn.Sequential(
            nn.Linear(hidden_size, act_dim),
            nn.Sigmoid() if action_tanh else nn.Identity()
        )
        self.predict_return = nn.Linear(hidden_size, 1)
        #return, actions and states are reconstructed from hidden to original size
    
    
    def forward(self, states, actions, returns_to_go, timesteps, attention_mask=None):
        batch_size, seq_length = states.shape[0], states.shape[1]

        print(f"batch_timesteps device: {timesteps.device}")
        print(f"Embedding layer device: {self.embed_timestep.weight.device}")
        print(f"Embedding layer  for timesteps weight shape: {self.embed_timestep.weight.shape}")
        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long, device=states.device)
        # literally u should save data sets as 3d tensors first dim shows number of episodes 
        # corresponding to batch size, second episode length or no of timesteps, 
        # whereas third the no of states pro step
        #batch size refers to how many trajectories we process parallely
        
        #if no attention mask is provided, one is created which tells the model all tokens should be attended
        # embed each modality with a different head
        # all the states, actions, returns, and timesteps for each episode 
        # are embedded at once
        # Compute returns-to-go from rewards
        # Ensure timesteps are within valid range
# Print to check the range
        # Modulo operation to wrap values around the embedding range
        print('timesteps.min():', timesteps.min())
        print('timesteps.max():', timesteps.max())
        print('timesteps.shape:', timesteps.shape)
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        returns_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)

        # time embeddings are treated similar to positional embeddings
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings

        # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # which works nice in an autoregressive sense since states predict actions
        stacked_inputs = torch.stack( #shape after stack (batch_size, 3, seq_length, hidden_size)
            (returns_embeddings, state_embeddings, action_embeddings), dim=1
        ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs) #layer normalization
        #we flatten second third dimension into one: 3*seqlength
        # to make the attention mask fit the stacked inputs, have to stack it as well
        stacked_attention_mask = torch.stack(
        (attention_mask, attention_mask, attention_mask), dim=1
        ).permute(0, 2, 1).reshape(batch_size, 3 * seq_length)


        #reshape the attention mask to be applied to the trio return state action
        # we feed in the input embeddings (not word indices as in NLP) to the model
        print(f"Stacked input shape: {stacked_inputs.shape}")
        print(f"Stacked attention mask shape: {stacked_attention_mask.shape}")
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']
        print(f"Transformer output shape: {x.shape}")
        x = x.reshape(batch_size, seq_length, 3, self.hidden_size).permute(0, 2, 1, 3)
        print(f"State embeddings shape: {state_embeddings.shape}")
        print(f"Action embeddings shape: {action_embeddings.shape}")
        print(f"Returns embeddings shape: {returns_embeddings.shape}")
        print(f"Time embeddings shape: {time_embeddings.shape}")
        print(f"Stacked inputs shape: {stacked_inputs.shape}")
        print(f"Stacked attention mask shape: {stacked_attention_mask.shape}")
        print(f"Transformer output shape: {x.shape}")
        return_preds = self.predict_return(x[:,2])  # predict next return given state and action
        state_preds = self.predict_state(x[:,2])    # predict next state given state and action
        action_preds = self.predict_action(x[:,1])  # predict next action given state
        
        return state_preds, action_preds, return_preds

        #'last_hidden_state' contains the final state representation 
        # for each timestep in the sequence, which is 
        # the result of applying the transformer layers to the 
        # input embeddings.
#         The transformer processes the inputs through many self-attention and feedforward layers.
        # Each layer produces a "hidden state" — intermediate outputs.

        # But what you care about most is the output of the last layer —
        # because that's where the model has combined everything in the smartest way.

        # That's why 'last_hidden_state' is what we use!

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        
        #x[:, 0] will correspond to the embeddings for returns.
        # x[:, 1] will correspond to the embeddings for states.
        # x[:, 2] will correspond to the embeddings for actions.
        # get predictions
        # Debugging outputs

# x[:, 1]: embeddings at state positions sₜ → used to predict aₜ

# x[:, 2]: embeddings at action positions aₜ → used to predict s_{t+1} and R_{t+1}

    def get_action(self, states, actions, returns_to_go, timesteps, **kwargs):
        # we don't care about the past rewards in this model

        states = states.reshape(1, -1, self.state_dim) #ensures were getting a tensor with one ep
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)

        if self.max_length is not None: #truncates to max_length
            states = states[:,-self.max_length:]
            actions = actions[:,-self.max_length:]
            returns_to_go = returns_to_go[:,-self.max_length:]
            timesteps = timesteps[:,-self.max_length:]

            # pad all tokens to sequence length if any is shorter than max length
            attention_mask = torch.cat([torch.zeros(self.max_length-states.shape[1]), torch.ones(states.shape[1])])
            attention_mask = attention_mask.to(dtype=torch.long, device=states.device).reshape(1, -1)
            states = torch.cat(
                [torch.zeros((states.shape[0], self.max_length-states.shape[1], self.state_dim), device=states.device), states],
                dim=1).to(dtype=torch.float32)
            actions = torch.cat(
                [torch.zeros((actions.shape[0], self.max_length - actions.shape[1], self.act_dim),
                             device=actions.device), actions],
                dim=1).to(dtype=torch.float32)
            returns_to_go = torch.cat(
                [torch.zeros((returns_to_go.shape[0], self.max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
                dim=1).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], self.max_length-timesteps.shape[1]), device=timesteps.device), timesteps],
                dim=1
            ).to(dtype=torch.long)
        else:
            attention_mask = None

        _, action_preds, return_preds = self.forward(
            states, actions, returns_to_go, timesteps, attention_mask=None, **kwargs)

        return action_preds[0,-1] #the predicted action 
    #for the last step which he has seen til now, autoregressive problem
    
# Input (state, action, return, timestep)
#     ↓
# Embedding layers
#     ↓
# Add time embeddings
#     ↓
# Stack (R, S, A, R, S, A, ...)
#     ↓
# LayerNorm
#     ↓
# Transformer (multi-head self-attention)
#     ↓
# Predict heads (state_pred, action_pred, return_pred)
#     ↓
# Take LAST action prediction
#     ↓
# Return as action