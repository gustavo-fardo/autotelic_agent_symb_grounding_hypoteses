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
#modeb(you_see(var(object))).
#modeb(standing_on(var(object))).
#modeb(in_inventory(var(object))).
#modeb(goal(var(goal_type), var(object))).

#modeh(go_to(var(object))).
#modeh(release(var(object))). 
#modeh(grasp_action).

#maxv(3).

#pos(e1p1@1, { go_to(tiger) }, { grasp_action, go_to(carrot), go_to(cow), release(cucumber) }, { goal(grasp, tiger). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). seed(carrot). baby(cow). }).
#pos(e1p2@2, { grasp_action }, { go_to(tiger), go_to(carrot), go_to(cow), release(cucumber) },{ goal(grasp, tiger). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). seed(carrot). baby(cow). standing_on(tiger). }).
#pos(e2p1@1, { go_to(cow) }, { grasp_action, go_to(tiger), go_to(carrot), release(cucumber) }, { goal(grow, cow). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). seed(carrot). baby(cow). }).
#pos(e2p2@2, { release(cucumber) }, { grasp_action, go_to(tiger), go_to(carrot), go_to(cow) }, { goal(grow, cow). you_see(tiger). you_see(carrot). you_see(cow). in_inventory(cucumber). standing_on(cow). seed(carrot). baby(cow). }).

#bias("penalty(1, head(X)) :- in_head(X).").
#bias("penalty(1, body(X)) :- in_body(X).").
