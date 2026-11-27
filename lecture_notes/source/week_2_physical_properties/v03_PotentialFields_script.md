# Potential fields: narration script

*Derrick Hasterok*

**[0:01.4]** The gradient of a scalar potential gives the flux or force at every point.

**[0:06.8]** Conservation of mass, energy or charge ties the divergence of that flux to the sources.

**[0:12.6]** Combine the two and we get Poisson's equation, which governs gravity, magnetics, electrostatics, heat flow and groundwater.

**[0:21.1]** Lower a thermometer down a borehole that passes through three rocks: sandstone, shale, and granite. Heat is flowing steadily upward through all of them, the same amount of heat per second through every square meter of every layer. We'll say it is sixty milliwatts per square meter.

**[0:39.2]** The rocks differ in thermal conductivity, k. Sandstone conducts heat well, shale poorly, and granite sits in between.

**[0:46.1]** Here is a question. As the thermometer descends, in which layer does the temperature change fastest with depth? Pause the video, and make a prediction before I show you.

**[1:03.2]** Now watch the temperature profile as the thermometer goes down. It climbs gently through the sandstone, steeply through the shale, and gently again through the granite. The steepest gradient is in the poorest conductor, which surprises a lot of people.

**[1:18.6]** The same heat has to get through every layer. A poor conductor needs a steep temperature gradient to push that heat through, and a good conductor needs only a gentle one. The gradients here are about seventeen, forty, and twenty-one degrees per kilometer.

**[1:36.0]** In this video we will work out exactly why. We will build, from first principles, one equation for the potential, whether it is temperature, gravitational potential, electric potential, or hydraulic head. We will state what we are trying to find before each derivation, so that nothing arrives as magic.

**[1:54.8]** There are three steps. First, how a gradient in the potential produces a flux, which is a vector field. Second, how conservation of the stored quantity limits that flux. Third, we combine the two into the single equation above. Then we will see where it turns up.

**[2:13.7]** A potential is a scalar field: a single number at every point in space. Here the color shows its value, bright where the potential is high and dark where it is low. The lines connect points of equal potential, like the contours on a topographic map.

**[2:31.4]** Place a probe at one point, and ask how the potential changes around it. Moving in the x direction, it changes at a rate given by the partial derivative with respect to x. That is one number, drawn here as an arrow along x.

**[2:48.3]** Moving in the y direction gives a second rate, the partial derivative with respect to y. And in three dimensions there is a third, along z, which here points out of the page.

**[3:01.0]** Add the three, each multiplied by its unit vector, and we have a single arrow, the gradient of phi. It points in the direction in which the potential increases most steeply, and its length is how steep that increase is.

**[3:16.4]** Look at the geometry. The gradient is perpendicular to the line of constant potential through the probe, because moving along that line the potential does not change at all.

**[3:27.5]** Slide the probe across the map. Where the contours crowd together, the potential changes quickly and the arrow is long. Where they are far apart, the arrow is short.

**[3:38.7]** Now do that at every point. The scalar map has produced a vector field, an arrow at every location, each one pointing uphill and perpendicular to the contours.

**[3:49.5]** This is a remarkable economy. A scalar potential is one number at each point, but the vector field it generates has three. Knowing the one function gives us all three components, just by differentiating.

**[4:03.3]** So the gradient of a scalar gives a vector field. But why should a force, or a flux, be that particular vector field? Here is what we are trying to find: a relationship between a force field, F, which is what pushes things around, and a potential, phi, so that one scalar function can describe the whole force field.

**[4:26.0]** Start with work. Move a particle along a path, C, from point A to point B. Along each small step, d l, the force does work, F dotted with d l. Add up all the steps, and the total work is the line integral of F dot d l along the path.

**[4:46.0]** Now take a different route between the same two points. For a conservative field, such as gravity, the work is the same. Roll a ball up a hill by either path, and the energy change is the same.

**[5:00.6]** Path independence is a strong condition. The work can then depend only on where we start and where we finish, so it must be the difference of some function evaluated at the two ends. That function is the potential. The work done by the field is the potential at A, minus the potential at B.

**[5:22.8]** A statement about whole paths is hard to use. To get a local statement, shrink the path to one tiny step, d l. The tiny amount of work is minus the tiny change in the potential. But it is also the force dotted with d l.

**[5:40.5]** Both are the same small amount of work, so set them equal. The force dotted with d l equals minus d phi.

**[5:50.0]** Next, write d phi out. If we step by d x, d y, and d z, the chain rule says that phi changes by the x slope times d x, plus the y slope times d y, plus the z slope times d z.

**[6:06.9]** Regroup that sum as a dot product between two vectors. The first holds the three slopes. The second holds the three steps. That is a dot product.

**[6:17.3]** The vector of slopes is exactly the gradient we met a moment ago, and the vector of steps is d l. So d phi is the gradient of phi, dotted with d l.

**[6:30.0]** Substitute that for d phi in our small-step equation.

**[6:33.4]** This is true for any step we choose, so let's use that. First bring everything to one side. Add the gradient dotted with d l to both sides.

**[6:44.2]** On the right, minus the gradient term and plus the gradient term cancel, and leave zero.

**[6:50.3]** Now factor out d l. The force plus the gradient of phi, dotted with d l, is zero.

**[6:57.3]** Write the dot product out in components. The x parts multiply d x, the y parts multiply d y, and the z parts multiply d z. Their sum is zero, for any choice of step.

**[7:10.7]** Now choose a step along x only. Then d y and d z are zero, and the y and z terms vanish. This is allowed, because the equation has to hold for every step.

**[7:23.8]** What is left is the x bracket, times d x, equal to zero. Divide by d x, and the x component of the force plus the x slope of phi is zero.

**[7:36.1]** Move the slope to the other side.

**[7:38.8]** Choosing steps along y and along z gives the same result for the other two components. Put the three components back together, and the force is minus the gradient of phi.

**[7:50.7]** The force points directly downhill, perpendicular to the contours, and its strength is the steepness. These are exactly the arrows we drew a moment ago, with the sign flipped.

**[8:01.9]** Notice what we assumed: no circulation, so that the work does not depend on the path. A theorem by Helmholtz says that any smooth vector field splits into a part like this, a gradient, and a part that circulates. Potential fields are the gradient part, and that is why one scalar function is enough. We will leave the circulating part to the notes.

**[8:26.9]** In geophysics we meet many fields besides forces: heat flux, electric current, fluid flow, chemical flux. They all respond to a potential gradient, but how strongly depends on the material. We absorb that into one number, k, and write J equals minus k grad phi. This constitutive law has many names, Newton, Fourier, Coulomb, Fick, but it is one idea. It is the first of our two ingredients.

**[8:53.1]** And now we can see why the borehole behaved as it did. The heat flux is the same in every layer. With z pointing down and the heat flowing up, that makes the temperature gradient equal to the flux divided by k. A small k means a big gradient.

**[9:11.9]** One warning about signs. Different fields attach different signs to their potential. Gravity defines its potential so that g is plus the gradient of U. Magnetics and electrical methods keep the minus sign, and geothermics reports heat flow upward as positive. In each topic we will state the convention, and you should check it every time.

**[9:34.2]** The second ingredient is conservation. Here is what we want: a relationship between how the flux, J, changes from place to place, and the sources that create the conserved quantity. We will find it by simple bookkeeping on a small box.

**[9:50.0]** Take a box with edges d x, d y, and d z. Whatever is being conserved, whether it is mass, heat, or charge, has a density, rho, so the box holds rho times its volume. We want to know how that stored amount changes with time.

**[10:07.7]** The stored amount can change in only two ways. Material can flow across the faces of the box. Or something inside can create or destroy it, at a rate s per unit volume. That is the source.

**[10:21.9]** Start with the two faces perpendicular to x. The flux, J x, is the amount crossing a unit area each second, and each face has area d y times d z. So the amount flowing in through the left face is J x at x, times d y d z.

**[10:41.2]** Out through the right face, at x plus d x, flows J x at x plus d x, times the same area. The net inflow through these two faces is what comes in, minus what goes out.

**[10:55.4]** But what is J x at x plus d x? For a small step, it is J x at x, plus the slope of J x times the step. That is the tangent line approximation, and it is as accurate as we need when d x is small.

**[11:13.9]** Substitute that expression for J x at x plus d x.

**[11:18.1]** Multiply out the bracket. The area factor multiplies both terms.

**[11:21.9]** Now the first two terms cancel exactly. What comes in through the left face, minus the part of what goes out that equals it. That leaves only the part due to the change of J x across the box.

**[11:36.9]** The faces perpendicular to y, and to z, work in exactly the same way. The net inflow through the y faces is minus the y derivative of J y, times the volume, and similarly for z.

**[11:50.8]** Add the three together. They all contain the same volume, so factor it out.

**[11:56.2]** The sum of those three derivatives is important enough to have a name. It is the divergence of J. It measures the net outflow of flux per unit volume.

**[12:07.3]** So the net inflow to the box is minus the divergence of J, times the volume.

**[12:13.5]** Now the bookkeeping. The rate of change of the stored amount is the net inflow, plus what the sources produce in the box.

**[12:22.3]** Substitute the net inflow we just found.

**[12:25.0]** Every term contains the same volume. Divide both sides by it, and it cancels everywhere. The result is the local conservation law: the rate at which the density changes is minus the divergence of the flux, plus the source.

**[12:40.0]** Finally, steady state. This does not mean that nothing is moving. Think of a river: water flows past all the time, yet its level stays the same, because as much arrives as leaves. In steady state the stored amount does not change, so the time derivative is zero.

**[12:58.5]** Add the divergence of J to both sides. On the right, minus the divergence and plus the divergence cancel. What remains is the divergence of the flux, equal to the source.

**[13:10.4]** Flux that leaves a point is balanced by what is produced there. That is conservation, in the form we need.

**[13:18.1]** Here is what that means in a picture. Where there is a source, more flux leaves a box than enters it: the divergence is positive. Where there is no source, what goes in comes out: the divergence is zero. And at a sink, more enters than leaves, so the divergence is negative.

**[13:38.9]** We now have two laws, and both involve the flux, J. Here is our goal: eliminate J, so that we have a single equation for the potential alone, one we can solve to find the potential from the sources.

**[13:53.9]** Take the first law, and substitute it into the conservation law, wherever J appears.

**[13:59.3]** If the property k is constant, the same everywhere, it can slide out in front of the divergence.

**[14:06.2]** What is left is the divergence of a gradient. Write it out in components. The x derivative of the x derivative, plus the same for y and for z. The sum of the three second derivatives has its own name: the Laplacian, written del squared.

**[14:23.5]** So replace the divergence of the gradient with the Laplacian.

**[14:27.4]** Divide both sides by minus k. The k cancels on the left, and on the right we are left with minus s over k.

**[14:36.6]** And there it is: the Laplacian of phi equals minus s over k. This is Poisson's equation. We did not assume it. It is what conservation, together with a flux that is proportional to a potential gradient, require.

**[14:51.2]** In a region with no sources, s is zero, and we get Laplace's equation. Poisson's equation says how sources create the potential. Laplace's equation says how the potential behaves away from the sources.

**[15:04.7]** Here a computer solves Poisson's equation. On the left is the source distribution: a source, in blue, and a sink, in red. On the right is the potential it produces.

**[15:16.2]** Now draw the flux, minus k grad phi. Arrows leave the source, and arrive at the sink, curving through the space between. In between nothing is created or destroyed, so the divergence is zero, and the potential has no hill or valley there. Only sources can make them. That is a hint of something we will meet again: potential fields are smooth.

**[15:40.9]** Now we can see what we have built. Three equations, with only the symbols changing from one field to the next. Table 3.1 shows how each field fits the pattern.

**[15:52.4]** In gravitation, the potential is U, the field is the gravitational acceleration, and the source is mass density.

**[15:59.3]** In magnetics, the potential V gives the magnetic field B. There are no free magnetic charges, so the source is the divergence of the magnetization.

**[16:09.0]** Electrostatics: the electric potential gives the electric field, and the source is electric charge density.

**[16:14.7]** In steady heat flow, temperature is the potential, heat flux is the field, and the source is the heat produced inside the rocks.

**[16:23.6]** Hydraulic head drives groundwater flow, with sources and sinks such as recharge and wells.

**[16:29.0]** And chemical concentration drives diffusion, with reactions as sources and sinks.

**[16:33.2]** Look at the signs. Gravity carries a plus, the others a minus. Those are conventions, not physics, and each topic will tell you which one it uses, so watch for it.

**[16:45.1]** Different physics, the same equation. If you can solve Poisson's equation for gravity, you have solved it for heat, for electricity, and for magnetics, and every property we derive from it will apply to all of them: smoothness, superposition, and the ambiguity of interpretation. We will see all three in the next videos.

**[17:07.1]** The gradient of a scalar potential gives the flux, or force, at every point. The flux is minus k times the gradient.

**[17:15.6]** Bookkeeping on a small box shows that the divergence of the flux equals the source, in steady state.

**[17:22.5]** Combine the two, and potentials in gravity, magnetics, electrostatics, heat flow and groundwater all satisfy Poisson's equation.

