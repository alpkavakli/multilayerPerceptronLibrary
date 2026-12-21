#ifndef generalMathFunctions
#define generalMathFunctions
#include <math.h>
#include <stdlib.h>
#define EulerNum  2.7182818294
#define epsilon 1e-12

double sign(double inp) 
{
	if (inp> 0)
		return 1;
	else if (inp == 0) {
		return 0;
	}
	else return -1;
}

double dotProduct(int lengthSize, double* vector1, double* vector2) //Between 2 same length sized vectors, we use it for weigted input sum.
{
	double sum = 0;
	for (int i = 0; i < lengthSize; i++)
	{
		sum += vector1[i] * vector2[i];
	}
	return sum;
}

double** createMatrix(int rowSize, int colSize)
{
	double** matrix = (double**)malloc(rowSize * sizeof(double*));
	//Fill the one dim arrays 
	for (int r = 0; r < rowSize; r++)
	{
		double* oneDim = (double*)calloc(colSize, sizeof(double) ) ;
		matrix[r] = oneDim;
	}
	return matrix;
}

double** matrixMultiplication(double** inp1, double** inp2, int inp1rowSize, int inp2colSize, int sameDimLength) //inp1's col and inp2's row size should be same. Returns the result matrix.
{
	// inp1rowSize * inp2colSize is the new matrices dimensions
	double** matrix = createMatrix(inp1rowSize, inp2colSize);
	for (int r = 0; r < inp1rowSize; r++) //Moving on input 1's rows
	{	
		for (int c = 0; c < inp2colSize; c++) //I have to give Input 2's columns one by one
		{
			for (int k = 0; k < sameDimLength; k++) //loop for dot product
			{
				matrix[r][c] += inp1[r][k] * inp2[k][c]; 
			}
		}
	}
	return matrix;
}

double** hadamardProduct(double** inp1, double** inp2, int rowSize, int colSize) //Element-wise multiplication. Input arrays row sizes and col sizes should be same to each other.
{
	double** matrix = createMatrix(rowSize, colSize);
	for (int r = 0; r < rowSize; r++)
	{
		for (int c = 0; c < colSize; c++)
		{
			matrix[r][c] = inp1[r][c] * inp2[r][c];
		}
	}
	return matrix;
}

double** transposedMatrixMultiplication(double** inp1, double** inp2, int inp1colSize, int inp2colSize, int sameDimLength) //Transposes first matrix, inp1's inp2's row size should be same. Returns the result matrix. 
{
	//Example: 2x4 matrix * 2x7 matrix, row sizes should be same columns will be different as we transpose 2x4
	// inp1colSize * inp2colSize is the new matrices dimensions,
	double** matrix = createMatrix(inp1colSize, inp2colSize);
	for (int k = 0; k < sameDimLength; k++) {//loop for dot product
		for (int r = 0; r < inp1colSize; r++) //Moving on input 1's rows
		{
			for (int c = 0; c < inp2colSize; c++) //I have to give Input 2's columns one by one
			{
					matrix[r][c] += inp1[k][r] * inp2[k][c]; //Not [r][k], we reversed it to represent transposed matrix.
			
			}
		}
	}
	return matrix;
}

#endif
