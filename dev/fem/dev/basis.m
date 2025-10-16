clc;clear;
syms x a b;

% Gauss-Legendre-0
% node1 = sym(0);
% nodes = [node1];

% Gauss-Legendre-1
% node1 = sym(-1/(2*sqrt(3)));
% node2 = sym(1/(2*sqrt(3)));
% nodes = [node1, node2];

% Gauss-Legendre-2
% node1 = sym(-1/2*sqrt(3/5));
% node2 = sym(0);
% node3 = sym(1/2*sqrt(3/5));
% nodes = [node1, node2, node3];

% Gauss-Legendre-3
% node1 = -0.430568155797026;
% node2 = -0.169990521792428;
% node3 = 0.169990521792428;
% node4 = 0.430568155797026;
node1 = sym(-a);
node2 = sym(-b);
node3 = sym(b);
node4 = sym(a);
nodes = [node1, node2, node3, node4];

% Gauss-Lobatto-0
% node1 = sym(0);
% nodes = [node1];

% Gauss-Lobatto-1
% node1 = sym(-1/2);
% node2 = sym(1/2);
% nodes = [node1, node2];

% Gauss-Lobatto-2
% node1 = sym(-1/2);
% node2 = sym(0);
% node3 = sym(1/2);
% nodes = [node1, node2, node3];

% Gauss-Lobatto-3
% node1 = sym(-1/2);
% node2 = sym(-1/(2*sqrt(5)));
% node3 = sym(1/(2*sqrt(5)));
% node4 = sym(1/2);
% nodes = [node1, node2, node3, node4];


% Number of nodes
n = length(nodes);

% Initialize an array to store the Lagrange basis functions
L = sym(zeros(1, n));
dL = sym(zeros(1, n));

% Compute the Lagrange basis polynomials l_i(x)
for i = 1:n
    % Start with the polynomial l_i(x) = 1
    Li = 1;
    for j = 1:n
        if j ~= i
            % Multiply by the corresponding Lagrange factor
            Li = Li * (x - nodes(j)) / (nodes(i) - nodes(j));
        end
    end
    % Store the result
    L(i) = horner(simplify(Li));
    dL(i) = horner(simplify(diff(L(i),x)));
end

% Display the results
for i = 1:n
    fprintf('L_%d(x) = ', i-1);
    disp(L(i));
end
for i = 1:n
    fprintf('dL_%d(x) = ', i-1);
    disp(dL(i));
end
