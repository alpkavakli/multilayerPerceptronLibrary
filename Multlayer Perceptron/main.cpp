#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <stdarg.h> //variadic functions
#include "ActivationFunctions.h"
#include "initilizationFunctions.h"
#include "LossFunctions.h"
//we need neuron structure which includes activation function and bias. We should also store the derivative of activation func.
// Activation function can be a struct, we can define many activation functions then in the structure we can change the one we are using while defining.
// Like neuron will have a struct ActivationFunction_t activationFunction inside
// 
// Then we have layers consisting of neurons. Input layer, hidden layer and output layer. We do not have to specify them, so I'll create a layer.
// 
// Our layer will have a weight matrix.
// I want to create a single array that contains pointers that has weight arrays for connections in each dimension.
// Input has 2 inputs and hidden layer1 has 4, hiddenlayer2 has 6 neurons we assume
// We should be able to represent 8 weights between input layer and hl1. Then we should also have 24 weights. This will be done dynamically
// 
// Okay so our model will have a general weight array, layers. Each layer can also be stored in an single dimension array.
// Layers should consist of 
// I will code the forward pass first and the loss function, then will reshape the structures to decide on where to store derivatives
// 
// We should also have a matrix that consists of each weights gradients.
// Our model can have a general learning rate, we can implement a dynamic algorithm for it later if we want to change each weight seperately
// We will think about that when we come to optimizers.

//I changed my mind again, I'm now going to be storing biases in a general matrix like weights not in neurons 
//also activation functions will be stored in each layer. We don't need neurons anymore, but i will still define the structure.



typedef struct { //deprived code
	double bias;
	activationFunction_t activationFunc;
}neuron_t;


typedef struct { //One layer, has neuron sizes and activation functions
	/* neuron_t* neurons; was going be an array that contains the neurons, we have matrix don't need to store neurons anymore */
	int neuronCount;
	activationFunction_t activationFunc;
}layer_t;

typedef struct {
	double** data;
	int tensorMapsElementCount;
	int *tensorLayersElementCount;
	int totalElementCount;
	bool initialized;
}tensor_t;

typedef struct { //an array of layers that stores each layer
	//I deleted the pointer arrays below as we already put them in tensors .data;
	 
	//double **weights; //array that stores weights, first step contains addresses of weight arrays that has the weights inside.
	//double **weightGrads; //same for its gradients

	//double** biases; //Array that stores bias for each layer, first layer contains addresses of bias arrays for each layer, 2nd layer contains the actual biases.
	//double** biasGrads; //same for its gradients

	layer_t *layers; // It contains each layer, its a one dim array of layers
	int layerCount;
	int* eachLayersNeuronCount; //I believe its helpful

	//lossFunction_t lossFunc; // If we want to store it, but we won't

	tensor_t weightTensor; //contains metadata and itself of the array that stores weights, first step contains addresses of weight arrays that has the weights inside. 
	tensor_t weightGradTensor;
	tensor_t biasTensor;
	tensor_t biasGradTensor;

	tensor_t weightedInputsTensor;
	tensor_t preActivationTensor;
	tensor_t postActivationTensor;
	bool initialized;
}model_t;




//We will be initializing weights, i want to make the init algorithm we choose to be changeable and i want to use he initilization algorithm at first.
int initializeWeights(double** weightsArrayMapper, int* eachLayersNeuronCount, int layerCount, tensor_t weightTensor)
{
	int i = 1;
	int j = 0;
	weightTensor.totalElementCount = 0;
	for ( i; i < layerCount; i++) //row
	{
		for (j; j < eachLayersNeuronCount[i]; j++) //col
		{
			weightsArrayMapper[i][j] = heInitilization(eachLayersNeuronCount[i - 1]);
			weightTensor.totalElementCount += 1;
		}
		//Each neuron creates one weight connection to the next layers each neuron. The amount of weights there are in a layer is the amount of neurons the previous layer has.
		//so eachLayersNeuronCount[i-1] has the number of weights we want to initialize in that layer.
		weightTensor.tensorLayersElementCount[i - 1] = eachLayersNeuronCount[i - 1];
	
	}
	weightTensor.tensorMapsElementCount = i;
	weightTensor.data = weightsArrayMapper;
	return true;
}
int initializeBias(double** biasArrayMapper, int* eachLayersNeuronCount, int layerCount, tensor_t biasTensor)
{
	int i = 0;
	biasTensor.totalElementCount = 0;
	for (i; i < layerCount; i++)
	{
		for (int j = 0; j < eachLayersNeuronCount[i]; j++)
		{
			biasArrayMapper[i][j] = (double)rand() /(double)RAND_MAX *6 ; //my lucky number is 6
			biasTensor.totalElementCount += 1;
 		}
		biasTensor.tensorLayersElementCount[i - 1] = eachLayersNeuronCount[i - 1];
		
	}
	biasTensor.tensorMapsElementCount = i;
	biasTensor.data = biasArrayMapper;
	return true;
}

//We need a func to initialize the model.
//It should set how many layers we have, and how many neurons we have in each layer. Also those layers activation functions.

void weightsAndBiasMapperSetter(int layerCount, double** weightsArrayMapper, double** weightsGradsArrayMapper, double** biasArrayMapper, double** biasGradsArrayMapper, int* eachLayersNeuronCount)
{
	//we calculate weight size by multiplying two consecutive layers neuron size, we assume that its a fully connected model
	for (int i = 0; i < layerCount - 1; i++)
	{
		int aWeightArraysSize = eachLayersNeuronCount[i] * eachLayersNeuronCount[i + 1];
		double* eachWeightArray = (double*)malloc(sizeof(double) * aWeightArraysSize);
		//set it to weightPointersArray
		weightsArrayMapper[i] = eachWeightArray;
		weightsGradsArrayMapper[i] = eachWeightArray;
	}

	for (int i = 0; i < layerCount; i++)
	{

		biasArrayMapper[i] = (double*)malloc(sizeof(double) * eachLayersNeuronCount[i]);
		biasGradsArrayMapper[i] = (double*)malloc(sizeof(double) * eachLayersNeuronCount[i]);
	}
}

void initializeLayers(int layerCount, int* eachLayersNeuronCount, layer_t* layers)
{
	int i = 0;
	for (i ; i < layerCount-1; i++)
	{
		layer_t eachLayer;
		//We used to create neurons array for each layer, deprecated code. We have matrices now.
		//neuron_t* neuronsForEachLayer = (neuron_t*)malloc(eachLayersNeuronCount[i] * sizeof(neuron_t));
		activationFunction_t ReLU = { forwardReLU, derivativeReLU };
		eachLayer = { eachLayersNeuronCount[i],ReLU };
		layers[i] = eachLayer;
	}
	for (i; i < layerCount - 1; i++)
	{
		layer_t eachLayer;
		//We used to create neurons array for each layer, deprecated code. We have matrices now.
		//neuron_t* neuronsForEachLayer = (neuron_t*)malloc(eachLayersNeuronCount[i] * sizeof(neuron_t));
		activationFunction_t Tanh = { forwardTanh, derivativeTanh }; //output layer, we use tanh, not sign cuz so we can get derivative of tanh but not sign.
		eachLayer = { eachLayersNeuronCount[i], Tanh };
		layers[i] = eachLayer;
	}
};

//Each layers neuron has its output. Ok so (weight * inputs) in a seperate tensor, same tensor shape of weights. 
//Then summing each weights that comes to the neuron, adding biases afterwards. Same shape with the eachLayersNeuronCount array. We will define the sum as z.
// Then send it to activation function, getting a. Another same shaped eachLayersNeuronCount array.
void initializeCalculationTensors(model_t model)
{
	double** weightedInputsMapArray = (double**)malloc(sizeof(double*)* model.weightTensor.tensorMapsElementCount);
	model.weightedInputsTensor.tensorMapsElementCount = model.weightTensor.tensorMapsElementCount;
	
	int elementCount = 0;

	for (int i = 0; i < model.weightTensor.tensorMapsElementCount; i++)
	{
		weightedInputsMapArray[i] = (double*) malloc( model.weightTensor.tensorLayersElementCount[i] * sizeof(double)) ;
		model.weightedInputsTensor.tensorLayersElementCount[i] = model.weightTensor.tensorLayersElementCount[i];
		elementCount++;
	}
	model.weightedInputsTensor.totalElementCount = elementCount;
	elementCount = 0;

	model.weightedInputsTensor.data = weightedInputsMapArray;
	model.weightedInputsTensor.initialized = true;

	//now preactivation and activation result holder tensors: They have the same shape as bias tensor
	double** preActivationMapArray = (double**)malloc(sizeof(double*) * model.biasTensor.tensorMapsElementCount);
	double** postActivationMapArray = (double**)malloc(sizeof(double*) * model.biasTensor.tensorMapsElementCount);

	for (int i = 0; i < model.biasTensor.tensorMapsElementCount; i++)
	{
		preActivationMapArray[i] = (double*)calloc(model.weightTensor.tensorLayersElementCount[i],  sizeof(double));
		postActivationMapArray[i] = (double*)calloc(model.weightTensor.tensorLayersElementCount[i], sizeof(double));
		
		model.postActivationTensor.tensorLayersElementCount[i] = model.preActivationTensor.tensorLayersElementCount[i] =  model.biasTensor.tensorLayersElementCount[i];
		elementCount++;
	}

	model.preActivationTensor.totalElementCount = model.postActivationTensor.totalElementCount = elementCount;
	model.postActivationTensor.data = postActivationMapArray;
	model.preActivationTensor.data = preActivationMapArray;

	model.postActivationTensor.initialized = true;
	model.preActivationTensor.initialized = true;
} //this tensor assignment should be a seperate function. There are useless redundancy here. tamamdır abi haberdar edersin


model_t initalizeModel(int layerCount, int *eachLayersNeuronCount) { //2 parameters, how many layers are there, and an array that contains how many neurons are there in each layer.
	model_t model;
	tensor_t weightTensor;
	tensor_t weightGradTensor;
	tensor_t biasTensor;
	tensor_t weightGradTensor;

	model.eachLayersNeuronCount = eachLayersNeuronCount;
	model.layerCount = layerCount;
	//initialize the layer
	
	layer_t* layers = (layer_t*)malloc(layerCount* sizeof(layer_t)); //created the array that contains each layer, didnt set each layer yet.
	//setting each layer below
	for (int i = 0; i < layerCount; i++)
	{
		layers[i].neuronCount = eachLayersNeuronCount[i];
		
	}
	initializeLayers(layerCount, eachLayersNeuronCount, layers);

	//create the weights array, remember weights array contains pointers between each layers weights.
	double** weightsArrayMapper = (double**)malloc(sizeof(double*) *( layerCount -1));
	double** weightsGradsArrayMapper = (double**)calloc(sizeof(double*), (layerCount - 1));
	double** biasArrayMapper = (double**)malloc(sizeof(double*) * (layerCount));
	double** biasGradsArrayMapper = (double**)malloc(sizeof(double*) * (layerCount));

	//initialize the weights and bias arrays
	weightsAndBiasMapperSetter(layerCount, weightsArrayMapper, weightsGradsArrayMapper, biasArrayMapper, biasGradsArrayMapper, eachLayersNeuronCount);

	//Now lets initialize the weights and biases inside the mappers
	weightTensor.initialized = initializeWeights(weightsArrayMapper, eachLayersNeuronCount, layerCount, weightTensor);
	biasTensor.initialized = initializeBias(biasArrayMapper, eachLayersNeuronCount, layerCount, biasTensor);


	model.layers = layers;


	model.initialized = true;
	return model;
}

//I want to concat the tensors and eachLayerNeuronCount. 
// When we initialize a model we have to set the eachLayerNeuronCount, and layer size.
// If we want to add more layers in the future, we will create another model, do the same steps, then we will concat the models.

bool initializeIntegerArray(int arraySize, int* eachLayersNeuronCountArray, ...) //We use this when we want to initialize an array that consists of integers.
{
	va_list args;
	va_start(args, arraySize);

	for (int i = 0; i < arraySize; i++)
	{
		eachLayersNeuronCountArray[i] = va_arg(args, int);
	}
}

void concatModels(int layerSize) {}; //remember to add a offset. The user should decide on where to add the new tensors
//if we want to add more layers to it later



void calculatePostActivation(activationFunction_t actFunc, double* preActivation, double* postActivation, int currentLayersNeuronSize) //Calculates the post activation for the given layer
{
	for (int i = 0; i < currentLayersNeuronSize; i++)
	{
		postActivation[i] = actFunc.forwardFunc(preActivation[i]);
	}
}



void calculatePreActivation(double* postActivation, double* weights, double* preActivation, double* bias, int previousLayersNeuronSize, int currentLayersNeuronSize)
{
	for (int i = 0; i < currentLayersNeuronSize; i++)
	{
		preActivation[i] = dotProduct(previousLayersNeuronSize, (weights + i * previousLayersNeuronSize), postActivation) + bias[i];
	}
}

double* calculateHiddenLayers(model_t model) //Does pre and post activation until we get the result
{
	for (int i = 0; i < model.layerCount - 1; i++) //for each layer we will calculate. Check the i and i+1, it may cause problems later
	{
		calculatePreActivation(model.postActivationTensor.data[i], model.weightTensor.data[i], model.preActivationTensor.data[i], model.biasTensor.data[i], model.eachLayersNeuronCount[i], model.eachLayersNeuronCount[i + 1]); //for preactivation we need 
		calculatePostActivation(model.layers[i].activationFunc, model.preActivationTensor.data[i], model.postActivationTensor.data[i + 1], model.eachLayersNeuronCount[i + 1]);
	}

	return model.postActivationTensor.data[model.layerCount - 1];
}

double calculateLoss(lossFunction_t lossFunc, double* otp, double* trueLabels, int size) {
	if (lossFunc.forwardLossFunction != NULL) return NAN;

	return lossFunc.forwardLossFunction(trueLabels, otp, size);
}
bool trainModel(model_t *model, double* inputs, double *pred, lossFunction_t lossFunc, double *trueLabels) //we also gotta decide on the loss function
{
	if (!model->initialized) return false;
	//We first get the inputs. We set the values of the first layer of our neural networks outputs
	//Lets set the inputs as the values of first layers
	for (int i = 0; i < model->postActivationTensor.tensorLayersElementCount[0]; i++){
		model->postActivationTensor.data[0][i] = inputs[i];
	}
	//Calculate forward pass
	double* otp = calculateHiddenLayers(*model);
	
	//Calculate loss, 
	double loss = calculateLoss(lossFunc, otp, trueLabels, model->eachLayersNeuronCount[model->layerCount - 1]);
	if (loss == NAN) return false;


	//Calculate gradients
	// 
	//Update weights and bias with an optimizer
	//return success
}

double calculateGradients(double* trueInputs, model_t model, lossFunction_t lossT)
{
	//Which variables do we need? True inputs, also trueInpSize == outputLayerNeuronSize
	//So how do we do backpropagation?
	/*
	Lets say it is 2 4 4 2, where 2 is the input 4 4 hidden relu 2 is output linear
	We gotta calculate dLoss/dOutput
	Lets say we use MSE loss = (trueY-guess)to2. In the 4th layer we have 2 neurons so we need an array with size 2
	We calculate the derivative, get trueY-guess, place the outputs and the true labels to the position.
	Okay what is our goal? Lets say we want to update the weight between the first element of layer3neuron1 and outputNeuron1.
	So we need the gradient for that neuron, dLoss/dWeight = dLoss/dOutput * dPostActivation(which is output)/dPreActivation * dPreActivation/dWeight,  
	which are the derivative of the output activation func, and the input from that comes to that weight, previous postAct
	We defined delta as dLoss/dOutput * dPostActivation(which is output)/dPreActivation previously


	*/
	
	//Calculating output:
	int layerCount = model.layerCount - 1; //layerCount except input layer
	int otpLSize = model.eachLayersNeuronCount[model.layerCount - 1];
	int postIndex=0, preIndex = 0, layerIndex = model.layerCount -1; 

	double** deltas = (double**)malloc(sizeof(double*) * layerCount);

	//Below goal is output deltas, so we will be looping through output layers neuron count, which what i call index of postIndex
	for (postIndex = 0; postIndex < otpLSize; postIndex++) 
	{
		int postLayerNeuronCount = model.eachLayersNeuronCount[layerIndex]; //Output layer
		int preLayerNeuronCount = model.eachLayersNeuronCount[layerIndex - 1]; //Last Hidden layer

		double* lossDerivative = (double*)malloc(sizeof(double)*otpLSize); //output layers neuron count = loss derivative amount
		double* lossDelta = (double*)malloc(sizeof(double) * otpLSize); //=  amount of deltas 

		//First: Lost derivative with respect to output(post-act)
		//Second: Output(post-act) with respect to pre-act
		//We then store those 2 together

		//to calc loss derivative, we need 
		lossDerivative[postIndex] = model.postActivationTensor.data[model.layerCount - 1][postIndex]; //I need to know the activation func's derivative, no we need lossfunc derivative first
		lossT.DerivativeLossFunction( trueInputs[postIndex], model.postActivationTensor.data[model.layerCount - 1][postIndex], otpLSize );

		lossDelta[postIndex] = lossDerivative[postIndex] * model.layers[otpLSize - 1].activationFunc.derivativeFunc(model.postActivationTensor.data[otpLSize][postIndex]);
		//We called delta the loss function with respect to postAct times derivative of postAct with respect to preAct

		model.biasGradTensor.data[model.layerCount-1][postIndex] = lossDelta[postIndex];
		
		// Will need another loop for it, we gotta go through each preIndex, which shows the previous neuron, postIndex shows the output neurons in this example
		for (preIndex = 0; preIndex < preLayerNeuronCount ; preIndex++) {
			model.weightGradTensor.data[layerIndex][postIndex*postLayerNeuronCount+ preIndex] += lossDelta[postIndex] * model.postActivationTensor.data[layerIndex-1][preIndex]	 ; //preLayers postAct is needed
			  //This is wrong check the inside parameters in the column
		}

		layerIndex--;
	}

	//Full loop, last time hopefully:
	/*
	Calculate output layer delta by multiplying loss functions derivative with respect to output post-act a times post act der respect to preact


	
	*/



	//Now after loss derivatives with respect to output, i should calculate output (postact) derivative with respect to preact
	
	//preIndex input layerdaki neuronları tutsun, postIndex the output layerdakileri tutsun, previous layers nth neuron is indexed by preIndex
	//I gotta calculate how does the postact output of one of the output neurons affect the loss
	//Then how does the weight that calculates that postAct affect the postAct, which is the idk we'll see ok input but 
	//model.layers[model.layerCount - 1].activationFunc.derivativeFunc
}
//we have tensor for weights and biases, bias has one more dimension than weights
//Then we have to store preactivation z and postactivation a values
//input x -> preActivation z = weighted inp sum(w*x) + bias -> post activation a = activationFunc(z)

//First we assigned first layer of postActivation matrix the inputs, postIndex = 0

//Then we do dot product between weighsTensor and postActivationTensor, both at postIndex. 
// if the previous layer has 5, current layer has 4 neurons, we do
// for(i=0, i<4;i++) dotProduct(5, preActivation, &weightTensor[] + i*5)
//We add it to preActivationTensor
//we apply the activationFunction in the layer at postIndex, then increment postIndex 
//add it to preActivationTensor[postIndex][theNeuronsLocation]
// in a loop for each neuron in the current layer, we do it


//A neurons # of taking inputs depends on how many neurons exits on the previous layer

int main(void)
{
	srand(time(NULL));
	model_t model;
	int layerSize = 4;
	int* eachLayersNeuronCountArray = (int*)malloc(sizeof(int)*layerSize);
	initializeIntegerArray(layerSize, eachLayersNeuronCountArray, 2, 4, 4, 2); //Each layer will have different amounts of values.
	model = initalizeModel(layerSize, eachLayersNeuronCountArray);
	//I didn't like it, I should be able to concat the layers, like first making the input layer size, then hidden layers, then output layers.

	int* inputsArray = (int*)malloc(sizeof(int) * model.eachLayersNeuronCount[0]);

	//Lets train the model, we will give the inputs and the model and get the prediction

	//we gotta make sure that input amount and the 
	initializeIntegerArray(model.eachLayersNeuronCount[0], inputsArray, 2, 4);
}

//add a free function that frees all the unused memory.