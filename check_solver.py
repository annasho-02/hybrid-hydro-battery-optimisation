import pyomo.environ as pyo

model = pyo.ConcreteModel()
model.x = pyo.Var(domain=pyo.NonNegativeReals)
model.limit = pyo.Constraint(expr=model.x <= 1)
model.objective = pyo.Objective(
    expr=model.x,
    sense=pyo.maximize,
)

solver = pyo.SolverFactory("gurobi_direct")
result = solver.solve(model, tee=True)

print("Solverstatus:", result.solver.termination_condition)

if result.solver.termination_condition == pyo.TerminationCondition.optimal:
    print("Optimal x:", pyo.value(model.x))