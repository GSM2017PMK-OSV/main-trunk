#pragma once

#include <random>

namespace cxx
{
    // defines pseudo random number generator based on Mersenne Twister 19937 generator
    class randomizer
    {
    public:
        randomizer(unsigned  seed = 0)
            : mRandomGeneratorEngine(seed)
            , mDistribution()
        {
        }

        // set random seed
        // @param randomSeed: Seed
        inline void set_seed(unsigned  randomSeed)
        {
            mRandomGeneratorEngine.seed(randomSeed);
        }

        // generate random 
        // @param : Max 
        // @param : Min 
        inline  ()
        {
            return mDistribution(mRandomGeneratorEngine);
        }

        inline  ( )
        {
            return mDistribution(mRandomGeneratorEngine) % ;
        }

        inline  ( ,  )
        {
            if ( == )
                return ();

            debug_assert( > );
            return  + (mDistribution(mRandomGeneratorEngine) % ( -  + 1));
        }

        // generate random float in range [0; 1]
        inline float generate_float()
        {
            return () / (mDistribution.max() * 1.0f + 1.0f);
        }

    private:
        std::mt19937 mRandomGeneratorEngine;
        std::<> mDistribution;
    };

} // namespace cxx