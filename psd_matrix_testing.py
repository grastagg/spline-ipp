import numpy as np
import matplotlib.pyplot as plt

def generate_vectors(dim, r_min, r_max):
    result_list = []
    r_min, r_max = int(r_min), int(r_max)
    for i in range(r_min, r_max):
        for j in range(r_min, r_max):
            if i == 0 and j == 0:
                continue
            result_list.append( np.array([i, j]).reshape(-1, 1) )
    return result_list

def main():
    A = np.array([ [1, 0.5], [0.5, 1] ])
    B = np.array([ [0.5, 0], [0, 1.5] ])
    #A = np.array([ [3, 0.5], [0.5, 3] ])
    #B = np.array([ [2, 0], [0, 2] ])
    #A = np.array([ [1, 0.9], [0.9, 1] ])
    #B = np.array([ [1, 0], [0, 1] ])
    A_B = A - B
    B_A = B - A
    print(f"A matrix:\n{A}\nB matrix:\n{B}")
    print(f"A_B matrix:\n{A_B}\nB_A matrix:\n{B_A}")

    A_e, A_v = np.linalg.eig(A)
    B_e, B_v = np.linalg.eig(B)
    A_B_e, A_B_v = np.linalg.eig(A_B)
    B_A_e, B_A_v = np.linalg.eig(B_A)

    print(f"\nA eigen values:\n{A_e}\nB eigen values:\n{B_e}")
    print(f"\nA eigen vectors:\n{A_v}\nB eigen vectors:\n{B_v}")
    print(f"\nA_B eigen values:\n{A_B_e}\nB_A eigen values:\n{B_A_e}")

    _, A_s, _ = np.linalg.svd(A)
    _, B_s, _ = np.linalg.svd(B)
    _, A_B_s, _ = np.linalg.svd(A_B)
    _, B_A_s, _ = np.linalg.svd(B_A)

    print(f"A singular values:\n{A_s}\nB singular values:\n{B_s}")
    print(f"A_B singular values:\n{A_B_s}\nB_A singular values:\n{B_A_s}")

    dim = 2
    range_min = -100
    range_max = 100
    two_D_vectors = generate_vectors(dim, range_min, range_max)

    A_func = [(vec.T @ A @ vec)[0][0] for vec in two_D_vectors]
    B_func = [(vec.T @ B @ vec)[0][0] for vec in two_D_vectors]

    A_array = np.array(A_func)
    B_array = np.array(B_func)

    A_B_array = A_array - B_array

    for val in A_B_array:
        if val <= 0:
            print("A - B is NOT PSD!!!!!!!!!!!!!!")
            break

    plt.plot(A_B_array)
    plt.axhline(y=0, color='r', linestyle='-')
    plt.title("Difference between function values")
    plt.show()

    #plt.plot(A_func, label='A values')
    #plt.plot(B_func, label='B values')
    #plt.title('Function Values')
    #plt.legend()
    #plt.show()

    #for vec in two_D_vectors:
    #    vec = vec.flatten()
    #    plt.scatter(vec[0], vec[1], color='r')
    #plt.title("All vectors to test")
    #plt.show()

if __name__=="__main__":
    main()







