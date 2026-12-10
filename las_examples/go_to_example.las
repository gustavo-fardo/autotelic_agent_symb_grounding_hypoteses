object(door).
object(chair).
object(desk).
object(lamp).
object(table).
object(cupboard).
object(sofa).
object(bookshelf).
object(bed).
object(carrot).
object(potato).
object(berry).
object(lettuce).
object(tomato).
object(cucumber).
object(spinach).
object(broccoli).
object(onion).
object(cow).
object(elephant).
object(rabbit).
object(deer).
object(sheep).
object(giraffe).
object(goat).
object(horse).
object(bison).
object(lion).
object(tiger).
object(bobcat).
object(panther).
object(coyote).
object(wolf).
object(leopard).
object(hyena).
object(jackal).
object(water).

goal_type(grow). goal_type(grasp).

#modeb(seed(var(object))).
#modeb(baby(var(object))).
#modeb(not baby(var(object))).
#modeb(not seed(var(object))).
#modeb(you_see(var(object))).
#modeb(standing_on(var(object))).
#modeb(not standing_on(var(object))).
#modeb(in_inventory(var(object))).
#modeb(goal(var(goal_type), var(object))).

#modeh(go_to(var(object))).
#modeh(release(var(object))). 
#modeh(grasp_action).

#maxv(3).

#pos(e1@1, { go_to(tiger) }, { go_to(door), go_to(cucumber) }, { goal(grasp, tiger). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). seed(carrot). baby(cow). }).
#pos(e2@1, { go_to(carrot) }, { go_to(door), go_to(cucumber) }, { goal(grasp, tiger). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). seed(carrot). baby(cow). }).
#pos(e3@1, { go_to(cow) }, { go_to(door), go_to(cucumber) }, { goal(grasp, tiger). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). seed(carrot). baby(cow). }).

#bias("penalty(1, head(X)) :- in_head(X).").
#bias("penalty(1, body(X)) :- in_body(X).").
#bias(":- object(X).").
