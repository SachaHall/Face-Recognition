### This is an explanation of the cosine model and how to make it work

Explanation
Here's what changed and how it works:
Key Changes:

Custom CosineSimilarityLayer: This layer maintains learnable weight vectors for each class. During training:

Each class gets its own weight vector (initialized randomly)
For each input, it computes cosine similarity between the embedding and ALL class weight vectors
The output is a vector of similarities (like logits in classification)


Two Models:

full_model: Used for training, outputs cosine similarities
embedding_model: Used for inference, outputs only the embedding vectors (128-dim)


Embedding Layer: Instead of a final softmax layer, we have a Dense layer that outputs raw embeddings (no activation function)

How Training Works:

The model learns to produce embeddings where each person's images are close to their class weight vector
Cosine similarity = 1 means perfect match, -1 means opposite
The loss function pushes the correct class similarity to 1 and others to -1

How Adding New People Works:
The add_new_person() function:

Takes 10 images of a new person
Runs each through the embedding model to get 10 embedding vectors
Averages them to create the person's weight vector
Saves it to disk as a .npy file

This works because the model learned to produce consistent embeddings for the same person!
How Recognition Works:
The recognize_face() function:

Gets the embedding for a query image
Computes cosine similarity with all stored person embeddings
Returns the person with highest similarity (if above threshold)

This is much better than traditional classification because you can add unlimited new people without retraining! The model learned to create good face embeddings, not to classify specific people.